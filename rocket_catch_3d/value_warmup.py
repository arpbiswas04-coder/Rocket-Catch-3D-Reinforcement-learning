"""Fit the critic to policy rollouts before resuming PPO; actor stays fixed."""
import numpy as np
import torch
from .curriculum import make_training_env


def warmup_critic(model, stage, episodes, rehearsal=0.2):
    env = make_training_env(stage, rehearsal)
    observations, returns = [], []
    try:
        for index in range(episodes):
            obs, _ = env.reset(seed=8000+index)
            episode_obs, rewards = [], []
            while True:
                action, _ = model.predict(obs, deterministic=False)
                episode_obs.append(obs.copy())
                obs, reward, done, truncated, _ = env.step(action)
                rewards.append(reward * .01)
                if done or truncated:
                    break
            total = 0.0
            targets = []
            for reward in reversed(rewards):
                total = reward + model.gamma * total
                targets.append(total)
            observations.extend(episode_obs)
            returns.extend(reversed(targets))
    finally:
        env.close()
    x = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=model.device)
    y = torch.as_tensor(returns, dtype=torch.float32, device=model.device).reshape(-1,1)
    parameters = list(model.policy.mlp_extractor.value_net.parameters()) + list(model.policy.value_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=.001)
    for _ in range(400):
        batch = torch.randint(len(x), (min(256, len(x)),), device=model.device)
        loss = (model.policy.predict_values(x[batch]) - y[batch]).square().mean()
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1)
        optimizer.step()
    model.policy.optimizer.state.clear()
    return {"episodes": episodes, "samples": len(x), "last_value_loss": float(loss.detach().cpu())}
