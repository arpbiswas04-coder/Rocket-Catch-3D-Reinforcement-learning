import os
import unittest
from unittest.mock import patch
import numpy as np
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.controller import demo_action

OFF_CLOSED = np.array([-1,-1,-1,0,0,0,-1,-1], dtype=np.float32)


class ThreeDimensionalTests(unittest.TestCase):
    def setUp(self):
        self.env = TowerCatch3D()
        self.env.reset(seed=42)

    def tearDown(self):
        self.env.close()

    def test_both_arms_attach_to_same_tower_carriage(self):
        model = self.env.model
        carriage = model.body("carriage").id
        self.assertEqual(model.body("left_arm").parentid, carriage)
        self.assertEqual(model.body("right_arm").parentid, carriage)
        self.assertEqual(model.body("carriage").parentid, model.body("tower").id)
        self.assertLess(self.env.data.xpos[model.body("left_arm").id, 0], -3)
        self.assertLess(self.env.data.xpos[model.body("right_arm").id, 0], -3)

    def test_independent_arm_motion_and_mount_clearance(self):
        self.env.reset(options={"position": [0,0,20], "velocity": [0,0,0]})
        hover = 2 * (1200*9.81/30000) - 1
        action = np.array([hover]*3 + [0,0,0,-1,1])
        for _ in range(120):
            self.env.step(action)
        left, right = self.env.data.qpos[self.env.hinge_q]
        self.assertLess(abs(left), 0.02)
        self.assertGreater(right, 0.30)
        carriage = self.env.model.geom("carriage_frame").id
        self.assertFalse(any(carriage in (contact.geom1, contact.geom2) for contact in self.env.data.contact))

    def test_real_support_without_thrust(self):
        self.env.reset(options={"position": [0,0,self.env.REST_Z+0.05], "velocity": [0,0,0], "arm_opening": 0})
        for _ in range(120):
            _,_,done,truncated,info = self.env.step(OFF_CLOSED)
            if done or truncated:
                break
        self.assertTrue(info["is_success"], info)
        self.assertTrue(self.env.contacts.all())
        self.assertAlmostEqual(self.env.position[2], self.env.REST_Z, delta=0.03)

    def test_open_arms_do_not_snap_booster_into_place(self):
        self.env.reset(options={"position": [0,0,self.env.REST_Z+0.1], "velocity": [0,0,0], "arm_opening": 0.35})
        for _ in range(15):
            self.env.step(np.array([-1,-1,-1,0,0,0,1,1]))
        self.assertFalse(self.env.contacts.any())
        self.assertLess(self.env.position[2], self.env.REST_Z)
        self.assertEqual(self.env.hold, 0)

    def test_fast_contact_fails(self):
        self.env.reset(options={"position": [0,0,self.env.REST_Z+0.3], "velocity": [0,0,-6], "arm_opening": 0})
        for _ in range(10):
            _,_,done,_,info = self.env.step(OFF_CLOSED)
            if done: break
        self.assertTrue(done)
        self.assertFalse(info["is_success"])
        self.assertEqual(info["reason"], "hard catch")

    def test_supported_engines_must_shut_down(self):
        self.env.reset(options={"position": [0,0,self.env.REST_Z+0.05], "velocity": [0,0,0], "arm_opening": 0})
        throttle = .08 * 1200 * 9.81 / 30000
        for _ in range(90):
            _,_,done,_,info = self.env.step(np.array([2*throttle-1]*3+[0,0,0,-1,-1]))
            self.assertFalse(done)
        self.assertTrue(self.env.contacts.all())
        self.assertEqual(self.env.hold, 0)

    def test_motion_in_two_lateral_axes_and_yaw(self):
        self.env.reset(options={"position": [0,0,20], "velocity": [0,0,0]})
        for _ in range(10):
            self.env.step(np.array([0,0,0,0.3,-0.3,0.5,1,1]))
        self.assertGreater(abs(self.env.position[0]), 0.001)
        self.assertGreater(abs(self.env.position[1]), 0.001)
        self.assertGreater(abs(self.env.rotation[0,1]), 0.001)
        quaternion = self.env.data.qpos[self.env.flight_q+3:self.env.flight_q+7]
        self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0, places=6)

    def test_scripted_moving_arm_catch(self):
        for _ in range(750):
            _,_,done,truncated,info = self.env.step(demo_action(self.env))
            if done or truncated: break
        self.assertTrue(info["is_success"], info)

    def test_gym_and_short_ppo_training(self):
        import torch
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        check_env(self.env, warn=True)
        model = PPO("MlpPolicy", self.env, n_steps=32, batch_size=32, n_epochs=1, seed=7, device="cpu")
        model.learn(64)
        obs,_ = self.env.reset(seed=7)
        self.assertEqual(model.predict(obs, deterministic=True)[0].shape, (8,))

    def test_seeded_trajectories_match(self):
        other = TowerCatch3D()
        a,_ = self.env.reset(seed=71)
        b,_ = other.reset(seed=71)
        np.testing.assert_array_equal(a,b)
        for _ in range(10):
            a = self.env.step(OFF_CLOSED)
            b = other.step(OFF_CLOSED)
            np.testing.assert_array_equal(a[0],b[0])
            self.assertEqual(a[1:], b[1:])
        other.close()

    def test_camera_controls_and_rendering(self):
        from rocket_catch_3d.viewer import SoftwareViewer
        import pygame
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            viewer = SoftwareViewer(window=True)
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3))
            pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, y=2, x=0))
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
            self.assertIn("close", viewer.events())
            self.assertEqual(viewer.elevation, 89)
            self.assertLess(viewer.distance, 43)
            image = viewer.draw(self.env)
            self.assertEqual(image.shape, (820,1360,3))
            self.assertEqual(image.dtype, np.uint8)
            viewer.close()

    def test_training_stages_are_seeded_and_keep_all_controls(self):
        for stage in ("settle", "catch", "approach"):
            env = TowerCatch3D(stage=stage)
            try:
                first, _ = env.reset(seed=123)
                second, _ = env.reset(seed=123)
                np.testing.assert_array_equal(first, second)
                self.assertEqual(env.action_space.shape, (8,))
                self.assertGreater(env.position[2], env.REST_Z)
                self.assertEqual(env.data.ncon, 0)
                env.step(np.zeros(8))
                self.assertGreater(env.throttles.min(), 0)
                self.assertTrue(np.all(env.data.ctrl > 0))
            finally:
                env.close()

    def test_settle_stage_is_physically_solvable(self):
        from evaluate3d import evaluate
        class EnginesOffArmsClosed:
            def predict(self, obs, deterministic=True):
                return OFF_CLOSED, None
        result = evaluate(EnginesOffArmsClosed(), "settle", episodes=5, seed=1000)
        self.assertEqual(result["successes"], 5, result)


if __name__ == "__main__":
    unittest.main()
