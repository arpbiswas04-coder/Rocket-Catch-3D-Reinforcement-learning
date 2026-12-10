"""Fixed input conditioning, stored inside the policy checkpoint."""
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class RecoveryFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=27)
        self.register_buffer("scale", torch.tensor(
            [10,10,10, 1,20,20,10, 5,5,5, 2,2,2, 1,1,1,
             1,1, 1,1, 1,1, 1,1, 1,1,1], dtype=torch.float32))

    def forward(self, observations):
        return observations * self.scale


class RecoveryGeometryFeatures(RecoveryFeatures):
    """State invariants, not control rules: distance, speed, tilt and heading."""
    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim = 31

    def forward(self, observations):
        base = super().forward(observations)
        w, x, y, z = observations[:,3:7].unbind(dim=1)
        tilt = torch.acos(torch.clamp(1-2*(x*x+y*y), -1+1e-7, 1-1e-7))
        yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)).abs()
        invariants = torch.stack([base[:,:2].norm(dim=1), base[:,7:9].norm(dim=1), tilt, yaw], dim=1)
        return torch.cat([base, invariants], dim=1)


class LongApproachFeatures(RecoveryGeometryFeatures):
    """Far-field scale plus near-field detail, fitted only in new checkpoints."""
    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim = 34

    def forward(self, observations):
        features = super().forward(observations)
        near = torch.tanh(features[:,:3])
        scale = features.new_ones(31)
        scale[:3] = .05
        scale[7:10] = .2
        scale[27] = .05
        scale[28] = .2
        return torch.cat([features*scale, near], dim=1)


def upgrade_geometry(model):
    """Add invariant inputs with zero weights, preserving existing outputs."""
    if isinstance(model.policy.features_extractor, RecoveryGeometryFeatures):
        return model
    condition_policy(model)
    kwargs = dict(model.policy_kwargs, features_extractor_class=RecoveryGeometryFeatures)
    upgraded = PPO("MlpPolicy", model.get_env(), n_steps=model.n_steps, batch_size=model.batch_size,
                   n_epochs=model.n_epochs, learning_rate=model.learning_rate, gamma=model.gamma,
                   ent_coef=model.ent_coef, policy_kwargs=kwargs, seed=42, device=model.device)
    old = model.policy.state_dict()
    state = upgraded.policy.state_dict()
    for key, target in state.items():
        if key not in old:
            continue
        if target.shape == old[key].shape:
            target.copy_(old[key])
        elif key in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
            target.zero_()
            target[:,:old[key].shape[1]].copy_(old[key])
        else:
            raise ValueError(f"Unexpected parameter shape while adding geometry inputs: {key}")
    upgraded.policy.load_state_dict(state)
    return upgraded


def condition_policy(model):
    """Change coordinates without changing the existing policy/value function."""
    policy = model.policy
    if isinstance(policy.features_extractor, RecoveryFeatures):
        return
    extractor = RecoveryFeatures(model.observation_space).to(model.device)
    with torch.no_grad():
        for network in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
            network[0].weight.div_(extractor.scale)
    policy.features_extractor = extractor
    policy.pi_features_extractor = extractor
    policy.vf_features_extractor = extractor
    policy.features_extractor_class = RecoveryFeatures
    model.policy_kwargs["features_extractor_class"] = RecoveryFeatures
    # Old optimizer moments were in the old coordinates.
    policy.optimizer.state.clear()
