import unittest
import io
from contextlib import redirect_stdout
import numpy as np
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.curriculum import PROFILES


class DistantApproachTests(unittest.TestCase):
    def test_climb_below_capture_height_is_not_ignored(self):
        env = TowerCatch3D(stage="inbound")
        try:
            env.reset(options={"position": [10,0,env.REST_Z-1], "velocity": [0,0,1],
                               "quaternion": [1,0,0,0], "angular_velocity": [0,0,0]})
            env.throttles[:] = 1200*9.81/30000
            action = np.array([2*env.throttles[0]-1]*3+[0,0,0,1,1])
            for _ in range(30):
                _,_,done,_,info = env.step(action)
                if done: break
            self.assertEqual(info["reason"], "re-ascent during approach")
            self.assertGreater(info["approach_reascent_m"], .25)
        finally:
            env.close()

    def test_training_augmentation_does_not_change_reference_flight(self):
        from bootstrap3d import collect
        with redirect_stdout(io.StringIO()):
            a, labels_a, outcomes_a = collect(None, ("catch",), 1, 1000, 1, False)
            b, labels_b, outcomes_b = collect(None, ("catch",), 1, 1000, 1, True)
        self.assertEqual(outcomes_a, outcomes_b)
        _, original_indices = np.unique(b[:,25], return_index=True)
        np.testing.assert_array_equal(a, b[original_indices])
        np.testing.assert_array_equal(labels_a, labels_b[original_indices])
        self.assertGreater(len(b), len(a))

    def test_camera_frames_far_booster_and_tower(self):
        from rocket_catch_3d.viewer import SoftwareViewer
        env = TowerCatch3D(stage="distant")
        viewer = SoftwareViewer()
        try:
            env.reset(seed=0)
            viewer.draw(env)
            points = np.array([[0,0,0], [0,0,25], env.position+[0,0,5]])
            eye, basis = viewer._camera()
            camera = (points-eye) @ basis.T
            xy = camera[:,:2]/camera[:,2,None]*950
            pixels = np.c_[xy[:,0]+viewer.SPLIT/2, viewer.HEIGHT/2-xy[:,1]]
            self.assertTrue(np.all(camera[:,2] > 0))
            self.assertTrue(np.all((pixels[:,0] > 0) & (pixels[:,0] < viewer.SPLIT)))
            self.assertTrue(np.all((pixels[:,1] > 0) & (pixels[:,1] < viewer.HEIGHT)))
        finally:
            viewer.close()
            env.close()

    def test_long_features_preserve_near_field_detail(self):
        import torch
        from rocket_catch_3d.features import LongApproachFeatures
        env = TowerCatch3D(stage="distant")
        try:
            feature = LongApproachFeatures(env.observation_space)
            obs,_ = env.reset(seed=1)
            output = feature(torch.tensor(obs[None]))
            self.assertEqual(output.shape, (1,34))
            self.assertTrue(torch.isfinite(output).all())
            a = np.zeros((1,27), dtype=np.float32)
            b = a.copy(); b[0,0] = .005
            self.assertGreater(float(feature(torch.tensor(b))[0,-3]-feature(torch.tensor(a))[0,-3]), .04)
        finally:
            env.close()

    def test_spawns_are_distant_and_seeded(self):
        for stage in ("inbound", "distant"):
            env = TowerCatch3D(stage=stage)
            try:
                for seed in range(20):
                    a,_ = env.reset(seed=seed)
                    b,_ = env.reset(seed=seed)
                    np.testing.assert_array_equal(a,b)
                    radius = np.linalg.norm(env.position[:2])
                    self.assertGreaterEqual(radius, PROFILES[stage]["radius"][0])
                    self.assertLessEqual(radius, PROFILES[stage]["radius"][1])
                    self.assertGreater(env.position[0], 0)
                    self.assertLess(env.velocity[2], 0)
                    self.assertEqual(env.max_steps, PROFILES[stage]["seconds"]*30)
            finally:
                env.close()

    def test_thrust_can_cause_real_ascent_but_episode_fails(self):
        env = TowerCatch3D(stage="inbound")
        try:
            env.reset(options={"position": [15,0,50], "velocity": [0,0,-.2],
                               "quaternion": [1,0,0,0], "angular_velocity": [0,0,0]})
            for _ in range(90):
                _,_,done,truncated,info = env.step(np.array([1,1,1,0,0,0,1,1]))
                if done or truncated:
                    break
            self.assertEqual(info["reason"], "re-ascent during approach")
            self.assertGreater(env.velocity[2], 0)  # Never clamp the physics.
            self.assertFalse(info["is_success"])
        finally:
            env.close()

    def test_legacy_stage_does_not_acquire_new_failure_rule(self):
        env = TowerCatch3D(stage="recovery")
        try:
            env.reset(options={"position": [0,0,20], "velocity": [0,0,1],
                               "quaternion": [1,0,0,0], "angular_velocity": [0,0,0]})
            env.throttles[:] = 1200*9.81/30000
            action = np.array([2*env.throttles[0]-1]*3+[0,0,0,1,1])
            for _ in range(20):
                _,_,_,_,info = env.step(action)
            self.assertGreater(info["max_reascent_m"], .25)
            self.assertNotEqual(info["reason"], "re-ascent during approach")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
