"""Deterministic 3D policy evaluation, with no scripted fallback."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.curriculum import STAGES


def evaluate(model, stage, episodes=20, seed=20000):
    if episodes < 1 or stage not in STAGES:
        raise ValueError("Use a valid stage and a positive episode count")
    env = TowerCatch3D(stage=stage)
    reasons = Counter()
    returns = []
    reascent, upward = [], []
    successful_reascent, successful_upward_distance = [], []
    approach_reascent = []
    try:
        for index in range(episodes):
            obs, _ = env.reset(seed=seed+index)
            total = 0.0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                total += reward
                if done or truncated:
                    reasons[info["reason"]] += 1
                    returns.append(total)
                    reascent.append(info["max_reascent_m"])
                    upward.append(info["upward_seconds"])
                    approach_reascent.append(info["approach_reascent_m"])
                    if info["is_success"]:
                        successful_reascent.append(info["max_reascent_m"])
                        successful_upward_distance.append(info["upward_distance_m"])
                    break
    finally:
        env.close()
    return {"stage": stage, "episodes": episodes, "seed_start": seed,
            "successes": reasons["caught"], "success_rate": reasons["caught"]/episodes,
            "mean_return": float(np.mean(returns)), "reasons": dict(reasons),
            "max_reascent_m": float(max(reascent)), "mean_upward_seconds": float(np.mean(upward)),
            "max_success_reascent_m": max(successful_reascent, default=None),
            "max_approach_reascent_m": max(approach_reascent),
            "max_success_upward_distance_m": max(successful_upward_distance, default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stage", choices=[*STAGES, "all"], required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=40000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("Episodes must be positive")
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    result = ([evaluate(model, stage, args.episodes, args.seed) for stage in STAGES]
              if args.stage == "all" else evaluate(model, args.stage, args.episodes, args.seed))
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
