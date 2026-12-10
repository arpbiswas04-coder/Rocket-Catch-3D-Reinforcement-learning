"""Train all eight 3D controls using PPO, with held-out catch evaluations."""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
import gymnasium as gym
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.curriculum import STAGES, PROFILES, make_training_env
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from evaluate3d import evaluate
from rocket_catch_3d.features import condition_policy
from rocket_catch_3d.value_warmup import warmup_critic


class CatchEvaluation(BaseCallback):
    def __init__(self, output, stage, every, episodes, stop_success=None, target_only=False):
        super().__init__()
        self.output, self.stage = output, stage
        self.every, self.episodes = every, episodes
        self.next_eval = every
        self.best = (-1, -float("inf"))
        self.stop_success = stop_success
        self.success_streak = 0
        self.target_only = target_only

    def assess(self):
        result = evaluate(self.model, self.stage, self.episodes)
        prior_stages = () if self.target_only else STAGES[:STAGES.index(self.stage)]
        retained = {stage: evaluate(self.model, stage, self.episodes, seed=30000+1000*index)["success_rate"]
                    for index, stage in enumerate(prior_stages)}
        retention_floor = min(retained.values(), default=result["success_rate"])
        result["settle_retention"] = retained.get("settle", result["success_rate"] if self.stage == "settle" else None)
        result["earlier_stage_retention"] = retained
        if self.stop_success is not None:
            self.success_streak = (self.success_streak + 1 if min(result["success_rate"], retention_floor) >= self.stop_success else 0)
        result["steps"] = self.num_timesteps
        with (self.output / "evaluations.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result)+"\n")
        self.model.save(self.output / "latest_model")
        score = (min(result["success_rate"], retention_floor),
                 result["success_rate"], result["mean_return"])
        if score > self.best:
            self.best = score
            self.model.save(self.output / "best_model")
        print("EVALUATION " + json.dumps(result), flush=True)

    def _on_training_start(self):
        self.assess()

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.assess()
            self.next_eval = self.num_timesteps + self.every
            if self.success_streak >= 3:
                print("Stopping after three consecutive qualifying validation checks; fresh evaluation follows.", flush=True)
                return False
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--stage", choices=STAGES, default="descent")
    parser.add_argument("--output", type=Path, help="New directory; defaults to a timestamped run")
    parser.add_argument("--resume", type=Path, help="Only a compatible 3D PPO checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=25000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--final-episodes", type=int, default=50)
    parser.add_argument("--rehearsal", type=float, default=0.2, help="Fraction of easier-stage starts during training")
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--condition-inputs", action="store_true")
    parser.add_argument("--exploration-std", type=float, help="Reset Gaussian action standard deviation")
    parser.add_argument("--stop-success", type=float, help="Stop after three validation checks at this success fraction")
    parser.add_argument("--warmup-critic", type=int, default=0, help="Policy rollout episodes for value-only fitting before PPO")
    parser.add_argument("--gamma", type=float, help="Discount factor; omitted preserves a resumed policy's setting")
    parser.add_argument("--clip-range", type=float, default=.2)
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--target-only-checks", action="store_true", help="Validate only the requested new task")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs") / f"3d-{args.stage}-{datetime.now():%Y%m%d-%H%M%S}"
    if min(args.steps, args.eval_every, args.eval_episodes, args.final_episodes, args.n_envs, args.rollout_steps) < 1 or args.output.exists():
        parser.error("Use a positive step count and a new output folder")
    if (not 0 <= args.rehearsal <= 1 or not 0 < args.learning_rate <= 0.01 or
            args.batch_size < 2 or args.n_envs * args.rollout_steps < args.batch_size or
            (args.n_envs * args.rollout_steps) % args.batch_size):
        parser.error("Invalid rehearsal/rate or rollout size (must be divisible by batch size >= 2)")
    if args.resume and not args.resume.is_file():
        parser.error("Resume checkpoint does not exist; include the .zip extension")
    if args.exploration_std is not None and not 0 < args.exploration_std <= 1:
        parser.error("Exploration standard deviation must be in (0, 1]")
    if args.stop_success is not None and not 0 < args.stop_success <= 1:
        parser.error("Stop success fraction must be in (0, 1]")
    if args.warmup_critic < 0:
        parser.error("Warmup episode count cannot be negative")
    if args.gamma is not None and not 0 < args.gamma < 1:
        parser.error("Gamma must be in (0, 1)")
    if not 0 < args.clip_range < 1 or (args.target_kl is not None and args.target_kl <= 0):
        parser.error("Use clip range in (0,1) and positive target KL")
    args.output.mkdir(parents=True)
    for source in (Path(__file__), Path(__file__).parent / "rocket_catch_3d/env.py",
                   Path(__file__).parent / "rocket_catch_3d/scene.xml",
                   Path(__file__).parent / "rocket_catch_3d/curriculum.py",
                   Path(__file__).parent / "rocket_catch_3d/features.py",
                   Path(__file__).parent / "rocket_catch_3d/value_warmup.py",
                   Path(__file__).parent / "evaluate3d.py"):
        shutil.copy2(source, args.output / source.name)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(algorithm="PPO", controls="all 8; no scripted fallback", profiles=PROFILES,
                  reward_scale=0.01, initialization=str(args.resume) if args.resume else "random network with hover throttle bias")
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.set_num_threads(1)
    env = make_vec_env(lambda: make_training_env(args.stage, args.rehearsal), n_envs=args.n_envs, seed=args.seed,
                       monitor_dir=str(args.output / "monitor"),
                       wrapper_class=lambda env: gym.wrappers.TransformReward(env, lambda reward: reward * 0.01))
    model = None
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device="cpu", seed=args.seed,
                             learning_rate=args.learning_rate, n_steps=args.rollout_steps,
                             batch_size=args.batch_size, clip_range=args.clip_range, target_kl=args.target_kl,
                             **({"gamma": args.gamma} if args.gamma is not None else {}))
        else:
            model = PPO("MlpPolicy", env, n_steps=args.rollout_steps, batch_size=args.batch_size, n_epochs=5,
                        learning_rate=args.learning_rate, ent_coef=0.005, gamma=args.gamma or .99,
                        clip_range=args.clip_range, target_kl=args.target_kl,
                        policy_kwargs={"net_arch": dict(pi=[128,128], vf=[128,128]), "log_std_init": -1.0},
                        device="cpu", seed=args.seed, verbose=1)
            with torch.no_grad():
                model.policy.action_net.bias[:3].fill_(2 * 1200 * 9.81 / 30000 - 1)
        if args.condition_inputs:
            condition_policy(model)
        config["effective_gamma"] = model.gamma
        (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if args.exploration_std is not None:
            with torch.no_grad():
                model.policy.log_std.fill_(torch.tensor(args.exploration_std).log().item())
        if args.warmup_critic:
            warmup = warmup_critic(model, args.stage, args.warmup_critic, args.rehearsal)
            (args.output / "critic_warmup.json").write_text(json.dumps(warmup, indent=2), encoding="utf-8")
            print("CRITIC WARMUP " + json.dumps(warmup), flush=True)
        model.set_logger(configure(str(args.output), ["stdout", "csv"]))
        callback = CatchEvaluation(args.output, args.stage, args.eval_every, args.eval_episodes, args.stop_success, args.target_only_checks)
        model.learn(args.steps, callback=callback)
        model.save(args.output / "final_model")
        callback.assess()
        result = evaluate(model, args.stage, args.final_episodes, seed=40000)
        (args.output / "final_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("FINAL " + json.dumps(result), flush=True)
        best = PPO.load(args.output / "best_model.zip", device="cpu")
        report_stages = (args.stage,) if args.target_only_checks else STAGES[:STAGES.index(args.stage)+1]
        report = [evaluate(best, stage, args.final_episodes, seed=50000) for stage in report_stages]
        (args.output / "best_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("BEST CHECKPOINT " + json.dumps(report), flush=True)
    except KeyboardInterrupt:
        if model is not None:
            model.save(args.output / "interrupted_model")
            print(f"Saved interrupted policy: {args.output / 'interrupted_model.zip'}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
