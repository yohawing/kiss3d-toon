//! View-frustum test for culling scene nodes against a camera.

use glamx::{Mat4, Pose3, Vec3, Vec4};

/// The six planes of a camera's view frustum, in world space.
///
/// Each plane is `(n, d)` with the inside on the side where `n·p + d >= 0`.
/// The planes are extracted from the view-projection matrix (Gribb–Hartmann),
/// so perspective and orthographic projections both work.
///
/// The near plane is taken as `z_clip >= -w`, the OpenGL depth range. For a
/// projection that maps depth to wgpu's `[0, 1]` (or reversed depth) this
/// plane lies on or behind the real near plane, so the test stays
/// conservative: it can keep an invisible box, never drop a visible one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// Builds the frustum of a camera from its view transform and projection.
    pub(crate) fn from_view_projection(view: Pose3, proj: Mat4) -> Frustum {
        Frustum::from_matrix(proj * view.to_mat4())
    }

    /// Builds the frustum from a world-to-clip matrix.
    pub(crate) fn from_matrix(m: Mat4) -> Frustum {
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        Frustum {
            planes: [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 + r2, r3 - r2],
        }
    }

    /// Whether the world-space box `min..=max` lies entirely outside the
    /// frustum, that is, all eight corners are outside one of its planes.
    ///
    /// A box with a NaN or inverted (`min > max`) extent is never outside.
    pub(crate) fn excludes_aabb(&self, min: Vec3, max: Vec3) -> bool {
        if !(min.x <= max.x && min.y <= max.y && min.z <= max.z) {
            return false;
        }
        self.planes.iter().any(|p| {
            // The corner farthest along the plane normal: if even it is outside,
            // every corner is.
            let corner = Vec3::new(
                if p.x >= 0.0 { max.x } else { min.x },
                if p.y >= 0.0 { max.y } else { min.y },
                if p.z >= 0.0 { max.z } else { min.z },
            );
            p.x * corner.x + p.y * corner.y + p.z * corner.z + p.w < 0.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Frustum;
    use glamx::glam::camera::rh::proj::{directx, opengl};
    use glamx::{Mat4, Pose3, Vec3};

    // Camera at the origin looking down -Z (identity view), 90° vertical FOV,
    // square aspect, near 1, far 10.
    fn perspective() -> Frustum {
        let proj: Mat4 = opengl::perspective(std::f32::consts::FRAC_PI_2, 1.0, 1.0, 10.0);
        Frustum::from_view_projection(Pose3::IDENTITY, proj)
    }

    // Orthographic box x,y in [-2, 2], depth 1..10, wgpu [0, 1] depth.
    fn orthographic() -> Frustum {
        let proj: Mat4 = directx::orthographic(-2.0, 2.0, -2.0, 2.0, 1.0, 10.0);
        Frustum::from_view_projection(Pose3::IDENTITY, proj)
    }

    fn unit_box_at(c: Vec3) -> (Vec3, Vec3) {
        (c - Vec3::splat(0.5), c + Vec3::splat(0.5))
    }

    #[test]
    fn box_inside_is_kept() {
        let (min, max) = unit_box_at(Vec3::new(0.0, 0.0, -5.0));
        assert!(!perspective().excludes_aabb(min, max));
        assert!(!orthographic().excludes_aabb(min, max));
    }

    #[test]
    fn box_outside_each_plane_is_culled() {
        let f = perspective();
        // At depth 5 the frustum spans |x|, |y| <= 5.
        for c in [
            Vec3::new(-7.0, 0.0, -5.0), // left
            Vec3::new(7.0, 0.0, -5.0),  // right
            Vec3::new(0.0, -7.0, -5.0), // bottom
            Vec3::new(0.0, 7.0, -5.0),  // top
            Vec3::new(0.0, 0.0, -0.2),  // in front of the near plane
            Vec3::new(0.0, 0.0, -12.0), // beyond the far plane
        ] {
            let (min, max) = unit_box_at(c);
            assert!(f.excludes_aabb(min, max), "{:?} should be culled", c);
        }
    }

    #[test]
    fn box_straddling_a_plane_is_kept() {
        let f = perspective();
        for c in [
            Vec3::new(5.0, 0.0, -5.0),
            Vec3::new(0.0, -5.0, -5.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 0.0, -10.0),
        ] {
            let (min, max) = unit_box_at(c);
            assert!(!f.excludes_aabb(min, max), "{:?} should be kept", c);
        }
    }

    #[test]
    fn box_enclosing_the_frustum_is_kept() {
        let f = perspective();
        assert!(!f.excludes_aabb(Vec3::splat(-100.0), Vec3::splat(100.0)));
        assert!(!orthographic().excludes_aabb(Vec3::splat(-100.0), Vec3::splat(100.0)));
    }

    #[test]
    fn box_behind_the_camera_is_culled() {
        let (min, max) = unit_box_at(Vec3::new(0.0, 0.0, 5.0));
        assert!(perspective().excludes_aabb(min, max));
        // A wide box behind the camera still projects nowhere.
        assert!(perspective().excludes_aabb(Vec3::new(-50.0, -50.0, 2.0), Vec3::splat(50.0)));
    }

    #[test]
    fn view_transform_moves_the_frustum() {
        // Camera at (100, 0, 0) still looking down -Z.
        let proj: Mat4 = opengl::perspective(std::f32::consts::FRAC_PI_2, 1.0, 1.0, 10.0);
        let eye = Pose3::from_translation(Vec3::new(100.0, 0.0, 0.0));
        let f = Frustum::from_view_projection(eye.inverse(), proj);
        let (min, max) = unit_box_at(Vec3::new(100.0, 0.0, -5.0));
        assert!(!f.excludes_aabb(min, max));
        let (min, max) = unit_box_at(Vec3::new(0.0, 0.0, -5.0));
        assert!(f.excludes_aabb(min, max));
    }

    #[test]
    fn orthographic_planes() {
        let f = orthographic();
        for c in [
            Vec3::new(-3.0, 0.0, -5.0),
            Vec3::new(3.0, 0.0, -5.0),
            Vec3::new(0.0, -3.0, -5.0),
            Vec3::new(0.0, 3.0, -5.0),
            Vec3::new(0.0, 0.0, -11.0),
        ] {
            let (min, max) = unit_box_at(c);
            assert!(f.excludes_aabb(min, max), "{:?} should be culled", c);
        }
        for c in [
            Vec3::new(2.0, 0.0, -5.0),
            Vec3::new(0.0, -2.0, -5.0),
            Vec3::new(0.0, 0.0, -10.0),
            // Orthographic has no perspective narrowing: far corners stay in.
            Vec3::new(1.4, 1.4, -9.0),
        ] {
            let (min, max) = unit_box_at(c);
            assert!(!f.excludes_aabb(min, max), "{:?} should be kept", c);
        }
    }

    #[test]
    #[ignore = "requires a GPU; renders a headless frame"]
    fn culled_node_skips_its_draw() {
        use crate::camera::OrbitCamera3d;
        use crate::scene::SceneNode3d;
        use crate::window::Window;

        let mut window =
            pollster::block_on(Window::new_headless_with_setup(64, 64, Default::default()));
        let mut camera = OrbitCamera3d::new(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
        let mut scene = SceneNode3d::empty();
        let mut inside = scene.add_cube(1.0, 1.0, 1.0);
        let mut outside = scene.add_cube(1.0, 1.0, 1.0);
        outside.set_position(Vec3::new(100.0, 0.0, 0.0));

        let mut draws = |window: &mut Window, scene: &mut SceneNode3d| {
            // Two frames so the camera has picked up the viewport size.
            pollster::block_on(window.render_3d(scene, &mut camera));
            pollster::block_on(window.render_3d(scene, &mut camera));
            window.last_frame_draw_calls()
        };
        let unbounded = draws(&mut window, &mut scene);
        inside.set_culling_bounds(Some(unit_box_at(Vec3::ZERO)));
        outside.set_culling_bounds(Some(unit_box_at(Vec3::new(100.0, 0.0, 0.0))));
        let bounded = draws(&mut window, &mut scene);
        assert!(unbounded >= 2, "{}", unbounded);
        assert_eq!(bounded, unbounded - 1);
        outside.set_culling_bounds(None);
        assert_eq!(draws(&mut window, &mut scene), unbounded);
    }

    #[test]
    #[ignore = "requires a GPU; renders headless frames"]
    fn render_bundle_node_draws_like_direct_draws() {
        use crate::camera::OrbitCamera3d;
        use crate::color::Color;
        use crate::scene::SceneNode3d;
        use crate::window::Window;

        let mut window =
            pollster::block_on(Window::new_headless_with_setup(64, 64, Default::default()));
        let mut camera = OrbitCamera3d::new(Vec3::new(0.0, 0.0, 8.0), Vec3::ZERO);
        let mut scene = SceneNode3d::empty();
        let mut group = scene.add_group();
        let mut cubes: Vec<SceneNode3d> = (0..6)
            .map(|i| {
                let mut cube = group.add_cube(1.0, 1.0, 1.0);
                cube.set_position(Vec3::new(i as f32 - 2.5, (i % 2) as f32 - 0.5, 0.0));
                cube.set_color(Color::new(
                    0.2 + 0.1 * i as f32,
                    0.8 - 0.1 * i as f32,
                    0.5,
                    1.0,
                ));
                cube
            })
            .collect();

        type Frame = (u32, Vec<u8>);
        fn frame(w: &mut Window, scene: &mut SceneNode3d, camera: &mut OrbitCamera3d) -> Frame {
            // Two frames so the camera has picked up the viewport size; the
            // second one replays the bundle the first recorded.
            pollster::block_on(w.render_3d(scene, camera));
            pollster::block_on(w.render_3d(scene, camera));
            (w.last_frame_draw_calls(), w.snap_image().into_raw())
        }
        fn on_off(
            w: &mut Window,
            scene: &mut SceneNode3d,
            group: &mut SceneNode3d,
            camera: &mut OrbitCamera3d,
        ) -> (Frame, Frame) {
            group.set_render_bundle(true);
            let on = frame(w, scene, camera);
            group.set_render_bundle(false);
            (on, frame(w, scene, camera))
        }
        let ((on_draws, on), (off_draws, off)) =
            on_off(&mut window, &mut scene, &mut group, &mut camera);
        assert!(off_draws >= 6, "{}", off_draws);
        assert_eq!(on_draws, off_draws);
        assert_eq!(on, off);
        // Moving and recoloring an object rewrites its uniforms only.
        group.set_render_bundle(true);
        frame(&mut window, &mut scene, &mut camera);
        cubes[0].set_position(Vec3::new(0.0, 1.5, 0.0));
        cubes[1].set_color(Color::new(1.0, 1.0, 0.0, 1.0));
        let ((_, on), (_, off)) = on_off(&mut window, &mut scene, &mut group, &mut camera);
        assert_eq!(on, off);
        // The node's box culls its whole subtree; its children's draws go.
        group.set_render_bundle(true);
        group.set_culling_bounds(Some(unit_box_at(Vec3::new(100.0, 0.0, 0.0))));
        let (culled_draws, _) = frame(&mut window, &mut scene, &mut camera);
        assert_eq!(culled_draws + 6, off_draws);
    }

    #[test]
    fn invalid_boxes_are_never_culled() {
        let f = perspective();
        // Inverted box far outside: not trusted.
        assert!(!f.excludes_aabb(Vec3::new(51.0, 0.0, -5.0), Vec3::new(50.0, 1.0, -4.0)));
        // NaN corner.
        assert!(!f.excludes_aabb(Vec3::new(f32::NAN, 50.0, -5.0), Vec3::new(60.0, 60.0, -4.0)));
        // Empty (infinity) box from an unfilled accumulator.
        assert!(!f.excludes_aabb(Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)));
    }
}
