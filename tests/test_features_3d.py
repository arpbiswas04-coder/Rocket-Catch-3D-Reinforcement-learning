import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch
from stable_baselines3 import PPO
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.features import condition_policy, RecoveryFeatures, upgrade_geometry
from rocket_catch_3d.value_warmup import warmup_critic


class FeatureTests(unittest.TestCase):
    def test_geometry_upgrade_preserves_outputs_and_serialization(self):
        torch.set_num_threads(1)
        env = TowerCatch3D(stage="recovery")
        try:
            model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, seed=4, device="cpu")
            obs = np.stack([env.reset(seed=i)[0] for i in range(8)])
            before = model.predict(obs, deterministic=True)[0]
            upgraded = upgrade_geometry(model)
            np.testing.assert_allclose(before, upgraded.predict(obs, deterministic=True)[0], atol=1e-6)
            with tempfile.TemporaryDirectory(dir=sys.prefix) as directory:
                path = Path(directory) / "geometry.zip"
                upgraded.save(path)
                loaded = PPO.load(path, device="cpu")
                np.testing.assert_allclose(before, loaded.predict(obs, deterministic=True)[0], atol=1e-6)
        finally:
            env.close()

    def test_checkpoint_selection_accounts_for_all_earlier_stages(self):
        from train3d import CatchEvaluation
        reports = [{"success_rate": rate, "mean_return": 0} for rate in (.95, 1, 1, .2)]
        with tempfile.TemporaryDirectory(dir=sys.prefix) as directory:
            callback = CatchEvaluation(Path(directory), "approach", 100, 10, stop_success=.9)
            callback.model = Mock()
            with patch("train3d.evaluate", side_effect=reports):
                callback.assess()
            self.assertEqual(callback.best[0], .2)
            self.assertEqual(callback.success_streak, 0)

    def test_critic_warmup_leaves_actor_unchanged(self):
        torch.set_num_threads(1)
        env = TowerCatch3D(stage="descent")
        try:
            model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, seed=4, device="cpu")
            actor = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
            before = [parameter.detach().clone() for parameter in actor]
            report = warmup_critic(model, "descent", 1)
            self.assertGreater(report["samples"], 0)
            self.assertTrue(np.isfinite(report["last_value_loss"]))
            for old, new in zip(before, actor):
                torch.testing.assert_close(old, new, atol=0, rtol=0)
        finally:
            env.close()

    def test_conditioning_preserves_actor_critic_and_checkpoint(self):
        torch.set_num_threads(1)
        env = TowerCatch3D(stage="descent")
        try:
            model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, seed=4, device="cpu")
            observations = np.stack([env.reset(seed=i)[0] for i in range(8)])
            tensor = torch.as_tensor(observations)
            before, _ = model.predict(observations, deterministic=True)
            with torch.no_grad():
                values = model.policy.predict_values(tensor).numpy()
            condition_policy(model)
            after, _ = model.predict(observations, deterministic=True)
            np.testing.assert_allclose(before, after, atol=1e-6)
            with torch.no_grad():
                np.testing.assert_allclose(values, model.policy.predict_values(tensor).numpy(), atol=1e-6)
            with tempfile.TemporaryDirectory(dir=sys.prefix) as directory:
                path = Path(directory) / "conditioned.zip"
                model.save(path)
                loaded = PPO.load(path, device="cpu")
                self.assertIsInstance(loaded.policy.features_extractor, RecoveryFeatures)
                np.testing.assert_allclose(after, loaded.predict(observations, deterministic=True)[0], atol=1e-6)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
