import unittest
import numpy as np
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.viewer import SoftwareViewer


class ViewerNavigationTests(unittest.TestCase):
    def test_zoom_keeps_cursor_plane_anchor_and_reaches_closeup(self):
        viewer = SoftwareViewer()
        cursor = (800, 250)
        _, basis = viewer._camera()
        anchor = viewer.target + ((cursor[0]-viewer.SPLIT/2)*basis[0] +
                                  (viewer.HEIGHT/2-cursor[1])*basis[1])*viewer.distance/950
        viewer.zoom(15, cursor)
        eye, basis = viewer._camera()
        p = basis @ (anchor-eye)
        pixel = [p[0]/p[2]*950+viewer.SPLIT/2, viewer.HEIGHT/2-p[1]/p[2]*950]
        np.testing.assert_allclose(pixel, cursor)
        self.assertLess(viewer.distance, 18)
        viewer.zoom(200, cursor)
        self.assertAlmostEqual(viewer.distance, .4)

    def test_pan_uses_screen_axes_and_disables_follow(self):
        viewer = SoftwareViewer()
        viewer.follow_booster = True
        old = viewer.target.copy()
        _, basis = viewer._camera()
        viewer.pan(100, 50)
        np.testing.assert_allclose(viewer.target-old, (-100*basis[0]+50*basis[1])*43/950)
        self.assertFalse(viewer.auto_frame)
        self.assertFalse(viewer.follow_booster)

    def test_near_plane_clips_instead_of_dropping_face(self):
        points = np.array([[-1,-1,-1], [1,-1,1], [1,1,1], [-1,1,-1.]])
        clipped = SoftwareViewer._clip_near(points)
        self.assertEqual(len(clipped), 4)
        self.assertTrue(np.all(clipped[:,2] >= .05-1e-12))

    def test_force_direction_matches_physics_and_close_views_render(self):
        env = TowerCatch3D(stage="distant")
        viewer = SoftwareViewer()
        try:
            env.reset(seed=42)
            env.gimbal[:] = [.1, -.08]
            env.throttles[:] = [.2,.4,.6]
            local = np.r_[np.sin(env.gimbal), 1.]
            np.testing.assert_allclose(env.thrust_direction_world, env.rotation @ (local/np.linalg.norm(local)))
            viewer.auto_frame = False
            viewer.follow_booster = True
            for distance, elevation in ((1.,-70), (10.,30), (.4,89)):
                viewer.distance, viewer.elevation = distance, elevation
                frame = viewer.draw(env)
                self.assertEqual(frame.shape, (820,1360,3))
                np.testing.assert_allclose(viewer.target, env.position)
        finally:
            viewer.close()
            env.close()
