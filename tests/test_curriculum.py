import unittest
import numpy as np
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.curriculum import STAGES, PROFILES, make_training_env


class CurriculumTests(unittest.TestCase):
    def test_start_ranges_and_clearance(self):
        for stage in STAGES:
            env = TowerCatch3D(stage=stage)
            profile = PROFILES[stage]
            try:
                spins = []
                for seed in range(60):
                    obs, _ = env.reset(seed=seed)
                    height = env.position[2] - env.REST_Z
                    self.assertGreaterEqual(height, profile["height"][0] - 1e-8)
                    self.assertLessEqual(height, profile["height"][1] + 1e-8)
                    self.assertTrue(np.all(np.abs(env.position[:2]) <= profile["offset"]))
                    self.assertGreaterEqual(-env.velocity[2], profile["fall"][0])
                    self.assertLessEqual(-env.velocity[2], profile["fall"][1])
                    self.assertTrue(np.isfinite(obs).all())
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertFalse(any(c.dist < 0 for c in env.data.contact))
                    spins.append(np.linalg.norm(env.omega))
                if profile["spin"]:
                    self.assertGreater(max(spins), 0)
            finally:
                env.close()

    def test_rehearsal_is_seeded_and_only_uses_easier_stages(self):
        first = make_training_env("approach", rehearsal=.5)
        second = make_training_env("approach", rehearsal=.5)
        try:
            stages = []
            for i in range(50):
                a, ai = first.reset(seed=71 if i == 0 else None)
                b, bi = second.reset(seed=71 if i == 0 else None)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(ai, bi)
                stages.append(ai["stage"])
            self.assertIn("approach", stages)
            self.assertIn("settle", stages)
            self.assertNotIn("recovery", stages)
        finally:
            first.close()
            second.close()

    def test_evaluation_stage_does_not_rehearse(self):
        env = TowerCatch3D(stage="recovery")
        try:
            for i in range(10):
                _, info = env.reset(seed=i)
                self.assertEqual(info["stage"], "recovery")
        finally:
            env.close()

    def test_angular_velocity_override(self):
        env = TowerCatch3D(stage="recovery")
        try:
            env.reset(seed=1, options={"angular_velocity": [.1, -.2, .3]})
            np.testing.assert_allclose(env.omega, [.1, -.2, .3])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
