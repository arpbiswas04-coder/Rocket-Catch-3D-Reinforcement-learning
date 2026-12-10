"""Demonstration-assisted initialization, explicitly separate from pure PPO.

The diagnostic teacher supplies labels only during training. Saved PPO policies
execute all eight controls directly and require no teacher at playback.
"""
import argparse
import json
import shutil
import math
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.curriculum import STAGES, DESCENDING_STAGES
from rocket_catch_3d.controller import demo_action
from rocket_catch_3d.features import RecoveryFeatures, LongApproachFeatures, upgrade_geometry
from evaluate3d import evaluate


def teacher_action(env):
    if env.contacts.any():
        return np.array([-1,-1,-1,0,0,0,-1,-1], dtype=np.float32)
    p, v, rotation = env.position, env.velocity, env.rotation
    strict_descent = env.stage in DESCENDING_STAGES
    if not strict_descent and p[2] - env.REST_Z < 2 and np.linalg.norm(p[:2]) < .12 and np.linalg.norm(v[:2]) < .18:
        action = demo_action(env)
        action[6:] = -1
        return action
    roll = math.atan2(rotation[2,1], rotation[2,2])
    pitch = math.asin(float(np.clip(-rotation[2,0], -1, 1)))
    yaw = math.atan2(rotation[1,0], rotation[0,0])
    height = p[2] - env.REST_Z
    misaligned = np.linalg.norm(p[:2]) > .08 or np.linalg.norm(v[:2]) > .12 or abs(yaw) > .04
    clearance_height = 6.5 if np.linalg.norm(p[:2]) > .5 or rotation[2,2] < math.cos(.1) else 3.0
    target_height = clearance_height if misaligned and height > 1.0 else 0.0
    target_vz = float(np.clip(.8*(target_height-height), -2, 1))
    if target_height == 0:
        target_vz = min(-.15, target_vz)
    if strict_descent:
        alignment_time = max(4.0, np.linalg.norm(p[:2])/1.5 + np.linalg.norm(v[:2]) + 6)
        target_vz = -float(np.clip((height-6)/alignment_time, .15, 6))
        if height < 6 and not misaligned:
            target_vz = -min(1.5, max(.15, height*.7))
    predicted_vz = v[2]
    if strict_descent:
        acceleration = env.throttles.sum()*env.MAX_ENGINE*rotation[2,2]/1200 - 9.81
        predicted_vz += .12*acceleration
    az = float(np.clip(2.5*(target_vz-predicted_vz), -5, 14))
    ax, ay = np.clip(-.3*p[:2]-1.0*v[:2], -2, 2)
    body_ax = math.cos(yaw)*ax + math.sin(yaw)*ay
    body_ay = -math.sin(yaw)*ax + math.cos(yaw)*ay
    desired_pitch = np.clip(body_ax/(9.81+az), -.15, .15)
    desired_roll = np.clip(-body_ay/(9.81+az), -.15, .15)
    angular_accel = np.array([12*(desired_roll-roll), 12*(desired_pitch-pitch), -4*yaw]) - np.array([6,6,2])*env.omega
    torque = env.model.body_inertia[env.rocket]*angular_accel
    force = float(np.clip(1200*(9.81+az)/max(.8, rotation[2,2]), 0, 30000))
    gimbals = np.clip(np.array([-torque[1], torque[0]])/max(1,force*3.8), -env.MAX_GIMBAL, env.MAX_GIMBAL)
    opening = -1 if height < 4 and not misaligned and rotation[2,2] > math.cos(.04) else 1
    if strict_descent:
        already_closed = float(np.mean(env.data.qpos[env.hinge_q])) < .05
        lateral_clearance = .14 if already_closed else .10
        capture_corridor = (abs(p[0]) < 1 and abs(p[1]) < lateral_clearance and
                            rotation[2,2] > math.cos(.06) and abs(yaw) < .08)
        opening = -1 if height < 6 and capture_corridor else 1
    return np.array([2*force/30000-1]*3 + list(gimbals/env.MAX_GIMBAL) +
                    [np.clip(torque[2]/400,-1,1), opening, opening], dtype=np.float32)


def collect(model, stages, episodes, seed, mixture, augment=False):
    rng = np.random.default_rng(seed)
    observations, actions = [], []
    results = []
    for stage in stages:
        env = TowerCatch3D(stage=stage)
        successes = 0
        try:
            for index in range(episodes):
                obs, _ = env.reset(seed=seed+index)
                episode_obs, episode_actions = [], []
                while True:
                    target = teacher_action(env)
                    episode_obs.append(obs.copy())
                    episode_actions.append(target.copy())
                    if augment and not env.contacts.any() and rng.random() < .3:
                        # Counterfactual state labels teach recovery from speed /
                        # actuator errors absent from a clean reference trajectory.
                        qv = env.data.qvel[env.flight_v:env.flight_v+3]
                        saved_v, saved_throttle = qv.copy(), env.throttles.copy()
                        try:
                            for _ in range(2):
                                qv[:] = saved_v + rng.uniform([-.2,-.2,-2], [.2,.2,2])
                                env.throttles[:] = np.clip(saved_throttle+rng.uniform(-.2,.2), 0, 1)
                                episode_obs.append(env._obs())
                                episode_actions.append(teacher_action(env))
                        finally:
                            qv[:] = saved_v
                            env.throttles[:] = saved_throttle
                    action = target if model is None or rng.random() < mixture else model.predict(obs, deterministic=True)[0]
                    obs, _, done, truncated, info = env.step(action)
                    if done or truncated:
                        successes += int(info["is_success"])
                        if model is not None or info["is_success"]:
                            observations.extend(episode_obs)
                            actions.extend(episode_actions)
                        break
        finally:
            env.close()
        results.append(dict(stage=stage, successes=successes, episodes=episodes))
        print("COLLECT " + json.dumps(results[-1]), flush=True)
    return np.asarray(observations), np.asarray(actions), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="catch")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Continue supervised initialization from an existing 3D policy")
    parser.add_argument("--geometry-features", action="store_true")
    parser.add_argument("--only-stage", action="store_true", help="Collect only the requested distribution")
    parser.add_argument("--long-inputs", action="store_true", help="Fresh policy with far-field and near-field state features")
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--augment-flight", action="store_true", help="Add training-only perturbed velocity/throttle state labels")
    parser.add_argument("--teacher-mix", type=float, default=.25)
    parser.add_argument("--student-first", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or min(args.episodes, args.rounds, args.epochs) < 1:
        parser.error("Use positive counts and a new output directory")
    if args.long_inputs and (args.resume or args.geometry_features):
        parser.error("Long-input initialization uses a fresh policy; omit resume and geometry-features")
    if not 0 < args.learning_rate <= .01 or args.eval_episodes < 1:
        parser.error("Use a positive learning rate <= .01 and positive evaluation count")
    if not 0 <= args.teacher_mix <= 1 or (args.student_first and not args.resume):
        parser.error("Teacher mix must be in [0,1]; student-first requires a checkpoint")
    args.output.mkdir(parents=True)
    config = dict(vars(args), output=str(args.output), resume=str(args.resume) if args.resume else None, method="teacher-labelled initialization + dataset aggregation; not pure RL")
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for source in [Path(__file__), Path("evaluate3d.py"), Path("rocket_catch_3d/env.py"), Path("rocket_catch_3d/controller.py"),
                   Path("rocket_catch_3d/features.py"), Path("rocket_catch_3d/curriculum.py"), Path("rocket_catch_3d/scene.xml")]:
        shutil.copy2(source, args.output / source.name)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    env = TowerCatch3D(stage=args.stage)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=128, n_epochs=5,
                policy_kwargs=dict(net_arch=dict(pi=[128,128], vf=[128,128]),
                                   features_extractor_class=LongApproachFeatures if args.long_inputs else RecoveryFeatures, log_std_init=-3),
                learning_rate=0.00003, ent_coef=0, seed=42, device="cpu")
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    if args.geometry_features:
        model = upgrade_geometry(model)
    parameters = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.learning_rate)
    stages = (args.stage,) if args.only_stage else STAGES[:STAGES.index(args.stage)+1]
    all_obs, all_targets = [], []
    def score_report(report):
        return (min(r["success_rate"] for r in report), sum(r["success_rate"] for r in report),
                -max(r.get("max_approach_reascent_m", r["max_reascent_m"]) for r in report),
                sum(r["mean_return"] for r in report))
    baseline = [evaluate(model, stage, args.eval_episodes, seed=20000) for stage in stages]
    best = score_report(baseline)
    model.save(args.output / "best_model")
    (args.output / "baseline_evaluation.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    try:
        for round_index in range(args.rounds):
            reference_only = round_index == 0 and not args.student_first
            obs, targets, rollouts = collect(None if reference_only else model, stages, args.episodes,
                                             1000+round_index*1000, 1 if reference_only else args.teacher_mix, args.augment_flight)
            all_obs.append(obs); all_targets.append(targets)
            x = torch.as_tensor(np.concatenate(all_obs), dtype=torch.float32)
            y = torch.as_tensor(np.concatenate(all_targets), dtype=torch.float32)
            # Small saturation margin makes exact engine-off / closed-arm labels
            # robust to approximation. Runtime still clips to physical limits.
            y = torch.where(y <= -.999, -1.05, torch.where(y >= .999, 1.05, y))
            for _ in range(args.epochs):
                order = torch.randperm(len(x))
                for batch in order.split(512):
                    mean = model.policy.get_distribution(x[batch]).distribution.mean
                    loss = ((mean-y[batch]).square() * torch.tensor([1,1,1,4,4,1,1,1])).mean()
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1)
                    optimizer.step()
            report = [evaluate(model, stage, args.eval_episodes, seed=20000) for stage in stages]
            score = score_report(report)
            if score > best:
                best = score
                model.save(args.output / "best_model")
            model.save(args.output / "latest_model")
            record = dict(round=round_index, samples=len(x), rollout_results=rollouts, policy_evaluation=report)
            with (args.output / "evaluations.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record)+"\n")
            print(json.dumps(record), flush=True)
            if score < best:
                saved = PPO.load(args.output / "best_model.zip", device="cpu")
                model.policy.load_state_dict(saved.policy.state_dict())
                optimizer.state.clear()
        model.save(args.output / "final_model")
    finally:
        env.close()


if __name__ == "__main__":
    main()
