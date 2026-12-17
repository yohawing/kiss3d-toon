//! Dynamic uniform buffer for batched GPU writes.
//!
//! This module provides a `DynamicUniformBuffer` that batches uniform data writes
//! to reduce the number of `write_buffer` calls per frame. Instead of writing each
//! object's uniforms individually, data is accumulated in CPU memory and flushed
//! to the GPU in a single operation.

use crate::context::Context;
use bytemuck::Pod;
use std::mem;

/// A dynamic uniform buffer that batches writes for better performance.
///
/// This buffer accumulates uniform data in CPU memory and flushes it to the GPU
/// in a single `write_buffer` call. Each entry is aligned to the GPU's minimum
/// uniform buffer offset alignment, allowing dynamic offsets in bind groups.
///
/// # Usage
///
/// ```ignore
/// let mut buffer = DynamicUniformBuffer::<MyUniforms>::new("my_uniforms");
///
/// // In render loop:
/// buffer.clear();
/// for object in objects {
///     let offset = buffer.push(&object.uniforms);
///     // Store offset for later use in render pass
/// }
/// buffer.flush(); // Single GPU write
/// // Now render using stored offsets
/// ```
pub struct DynamicUniformBuffer<T: Pod> {
    /// CPU-side data accumulator
    data: Vec<u8>,
    /// GPU buffer
    buffer: wgpu::Buffer,
    /// Current capacity in bytes
    capacity: u64,
    /// Alignment for each entry (from device limits)
    alignment: u64,
    /// Size of each entry (aligned)
    aligned_size: u64,
    /// Number of entries currently in the buffer
    count: usize,
    /// Label for debugging
    label: &'static str,
    /// Marker for the uniform type
    _marker: std::marker::PhantomData<T>,
}

impl<T: Pod> DynamicUniformBuffer<T> {
    /// Creates a new dynamic uniform buffer with a default initial capacity.
    ///
    /// # Arguments
    /// * `label` - Debug label for the GPU buffer
    pub fn new(label: &'static str) -> Self {
        Self::with_capacity(label, 256) // Start with space for 256 entries
    }

    /// Creates a new dynamic uniform buffer with the specified initial capacity.
    ///
    /// # Arguments
    /// * `label` - Debug label for the GPU buffer
    /// * `initial_capacity` - Initial number of entries to allocate space for
    pub fn with_capacity(label: &'static str, initial_capacity: usize) -> Self {
        let ctxt = Context::get();
        let alignment = ctxt.device.limits().min_uniform_buffer_offset_alignment as u64;

        // Calculate aligned size for each entry
        let unaligned_size = mem::size_of::<T>() as u64;
        let aligned_size = unaligned_size.div_ceil(alignment) * alignment;

        let capacity = aligned_size * initial_capacity as u64;

        let buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            data: Vec::with_capacity(capacity as usize),
            buffer,
            capacity,
            alignment,
            aligned_size,
            count: 0,
            label,
            _marker: std::marker::PhantomData,
        }
    }

    /// Returns the alignment requirement for uniform buffer offsets.
    #[inline]
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Returns the aligned size of each entry.
    #[inline]
    pub fn aligned_size(&self) -> u64 {
        self.aligned_size
    }

    /// Returns the number of entries currently in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Returns true if the buffer contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Clears the buffer for the next frame.
    ///
    /// This resets the CPU-side data but doesn't deallocate memory.
    pub fn clear(&mut self) {
        self.data.clear();
        self.count = 0;
    }

    /// Pushes a uniform entry and returns its byte offset in the buffer.
    ///
    /// The offset can be used with `render_pass.set_bind_group()` to select
    /// this entry using dynamic offsets. Note: `flush()` must be called
    /// after all pushes and before rendering.
    ///
    /// # Arguments
    /// * `value` - The uniform data to push
    ///
    /// # Returns
    /// The byte offset of this entry in the buffer (aligned to device requirements)
    pub fn push(&mut self, value: &T) -> u32 {
        let offset = (self.count as u64 * self.aligned_size) as u32;

        // Write the actual data
        let bytes = bytemuck::bytes_of(value);
        self.data.extend_from_slice(bytes);

        // Pad to alignment
        let padding = self.aligned_size as usize - bytes.len();
        self.data.extend(std::iter::repeat_n(0u8, padding));

        self.count += 1;
        offset
    }

    /// Flushes accumulated data to the GPU buffer.
    ///
    /// This performs a single `write_buffer` call with all accumulated data.
    /// The buffer will be grown if necessary. Returns true if the buffer
    /// was reallocated (requiring bind group recreation).
    pub fn flush(&mut self) -> bool {
        if self.data.is_empty() {
            return false;
        }

        let required_size = self.data.len() as u64;

        // Grow buffer if needed
        let reallocated = if required_size > self.capacity {
            self.grow(required_size);
            true
        } else {
            false
        };

        let ctxt = Context::get();
        ctxt.write_buffer(&self.buffer, 0, &self.data);

        reallocated
    }

    /// Grows the GPU buffer to accommodate the required size.
    fn grow(&mut self, required_size: u64) {
        let ctxt = Context::get();

        // Double capacity until it's enough
        let mut new_capacity = self.capacity;
        while new_capacity < required_size {
            new_capacity *= 2;
        }

        self.buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: new_capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_capacity;
    }

    /// Returns a reference to the underlying GPU buffer.
    #[inline]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Returns the current capacity of the buffer in bytes.
    #[inline]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }
}

/// A uniform buffer whose entries live in fixed slots that persist across frames.
///
/// Unlike [`DynamicUniformBuffer`], which is refilled from offset 0 every frame,
/// each user holds a [`UniformSlot`] for as long as it lives, so its dynamic
/// offset never changes (a prerecorded render bundle can keep it). A CPU mirror
/// of the whole buffer detects unchanged writes: only slots whose bytes changed
/// are sent to the GPU, so a still frame uploads nothing.
pub struct SlotUniformBuffer<T: Pod> {
    /// CPU copy of every slot, equal to the GPU contents after each `flush`.
    mirror: Vec<u8>,
    buffer: wgpu::Buffer,
    /// GPU buffer size in bytes.
    capacity: u64,
    aligned_size: u64,
    /// Slots handed out so far (free ones included).
    allocated: u32,
    /// Slots returned by dropped [`UniformSlot`]s, shared with them.
    free: std::rc::Rc<std::cell::RefCell<Vec<u32>>>,
    /// Slots written with new bytes since the last flush (may repeat).
    dirty: Vec<u32>,
    label: &'static str,
    _marker: std::marker::PhantomData<T>,
}

/// A slot of a [`SlotUniformBuffer`]; dropping it frees the slot.
pub struct UniformSlot {
    index: u32,
    free: std::rc::Weak<std::cell::RefCell<Vec<u32>>>,
}

impl Drop for UniformSlot {
    fn drop(&mut self) {
        if let Some(free) = self.free.upgrade() {
            free.borrow_mut().push(self.index);
        }
    }
}

impl<T: Pod> SlotUniformBuffer<T> {
    /// Creates an empty slot buffer with room for 256 slots.
    pub fn new(label: &'static str) -> Self {
        let ctxt = Context::get();
        let alignment = ctxt.device.limits().min_uniform_buffer_offset_alignment as u64;
        let aligned_size = (mem::size_of::<T>() as u64).div_ceil(alignment) * alignment;
        let capacity = aligned_size * 256;
        let buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            mirror: Vec::new(),
            buffer,
            capacity,
            aligned_size,
            allocated: 0,
            free: Default::default(),
            dirty: Vec::new(),
            label,
            _marker: std::marker::PhantomData,
        }
    }

    /// Hands out a free slot. Its contents are whatever was last written to it.
    pub fn alloc(&mut self) -> UniformSlot {
        let reused = self.free.borrow_mut().pop();
        let index = reused.unwrap_or_else(|| {
            self.allocated += 1;
            self.mirror
                .resize(self.allocated as usize * self.aligned_size as usize, 0);
            self.allocated - 1
        });
        UniformSlot {
            index,
            free: std::rc::Rc::downgrade(&self.free),
        }
    }

    /// Whether `slot` was handed out by this buffer.
    pub fn owns(&self, slot: &UniformSlot) -> bool {
        std::rc::Weak::ptr_eq(&slot.free, &std::rc::Rc::downgrade(&self.free))
    }

    /// Byte offset of `slot`, for `set_bind_group`'s dynamic offset.
    #[inline]
    pub fn offset(&self, slot: &UniformSlot) -> u32 {
        (slot.index as u64 * self.aligned_size) as u32
    }

    /// Stores `value` in `slot` and returns the slot's byte offset. The bytes
    /// reach the GPU on the next `flush`, only when they changed.
    pub fn write(&mut self, slot: &UniformSlot, value: &T) -> u32 {
        let offset = self.offset(slot);
        let bytes = bytemuck::bytes_of(value);
        let start = offset as usize;
        let stored = &mut self.mirror[start..start + bytes.len()];
        if stored != bytes {
            stored.copy_from_slice(bytes);
            self.dirty.push(slot.index);
        }
        offset
    }

    /// Sends the changed slots to the GPU. Returns true when the buffer was
    /// reallocated (bind groups referencing it must be recreated).
    pub fn flush(&mut self) -> bool {
        let ctxt = Context::get();
        let required = self.mirror.len() as u64;
        if required > self.capacity {
            let mut capacity = self.capacity;
            while capacity < required {
                capacity *= 2;
            }
            self.buffer = ctxt.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: capacity,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = capacity;
            self.dirty.clear();
            ctxt.write_buffer(&self.buffer, 0, &self.mirror);
            return true;
        }
        if self.dirty.is_empty() {
            return false;
        }
        self.dirty.sort_unstable();
        self.dirty.dedup();
        // Runs of slots closer than this gap are sent as one write: a write has a
        // fixed cost of its own, and too many runs fall back to one span.
        const GAP: u32 = 8;
        const MAX_RUNS: usize = 64;
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for &slot in &self.dirty {
            match runs.last_mut() {
                Some((_, end)) if slot <= *end + GAP => *end = slot,
                _ => runs.push((slot, slot)),
            }
        }
        if runs.len() > MAX_RUNS {
            runs = vec![(runs[0].0, runs.last().unwrap().1)];
        }
        let size = self.aligned_size as usize;
        for (first, last) in runs {
            let start = first as usize * size;
            let end = (last as usize + 1) * size;
            ctxt.write_buffer(&self.buffer, start as u64, &self.mirror[start..end]);
        }
        self.dirty.clear();
        false
    }

    /// Size of each slot in bytes (the uniform offset alignment applied).
    #[inline]
    pub fn aligned_size(&self) -> u64 {
        self.aligned_size
    }

    /// The GPU buffer.
    #[inline]
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// GPU buffer size in bytes.
    #[inline]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }
}
