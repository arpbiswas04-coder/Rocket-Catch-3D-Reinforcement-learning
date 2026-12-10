"""Orbit and inspect a single-tower, two-arm catch in real 3D physics."""
import argparse
import json
from pathlib import Path
import numpy as np
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.curriculum import STAGES, DESCENDING_STAGES
from rocket_catch_3d.controller import demo_action
from rocket_catch_3d.viewer import SoftwareViewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", choices=["demo", *STAGES], default="demo")
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--model", type=Path, help="A new 3D policy; 2D checkpoints are incompatible")
    parser.add_argument("--reference", action="store_true", help="Show the scripted training reference, not a learned policy")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--view", choices=["perspective", "side", "top"], default="perspective")
    parser.add_argument("--initial", action="store_true", help="Render the initial open-arm scene without stepping")
    args = parser.parse_args()
    if args.reference and args.model:
        parser.error("Choose reference or model, not both")
    if args.stage in DESCENDING_STAGES and not (args.reference or args.model or args.initial):
        parser.error("New distant stages require --model or --reference")
    env = TowerCatch3D(stage=args.stage)
    viewer = SoftwareViewer(window=not args.headless)
    if args.view == "side":
        viewer.azimuth, viewer.elevation = -90, 5
    elif args.view == "top":
        viewer.azimuth, viewer.elevation = -90, 89
    model = None
    reference_action = demo_action
    if args.reference:
        from bootstrap3d import teacher_action
        reference_action = teacher_action
        viewer.controller_label = "TRAINING REFERENCE"
    if args.model:
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        model = PPO.load(args.model, device="cpu")
        if model.observation_space.shape != (27,) or model.action_space.shape != (8,):
            parser.error("This checkpoint is not a 3D policy (27 observations, 8 actions).")
        viewer.controller_label = "LEARNED 3D POLICY"
    import pygame
    clock = pygame.time.Clock()
    writer = None
    if args.record:
        import imageio.v2 as imageio
        args.record.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args.record), fps=30, macro_block_size=1)
    limit = args.episodes or (1 if args.headless or args.initial else 0)
    episode = 0
    running, paused = True, False
    arm_override = None
    frame = None
    try:
        while running and (not limit or episode < limit):
            obs, _ = env.reset(seed=args.seed+episode)
            arm_override = None
            terminal_frames = 0
            while running:
                restart = False
                if not args.headless:
                    for command in viewer.events():
                        if command == "quit": running = False
                        elif command == "pause": paused = not paused
                        elif command == "reset": restart = True
                        elif command == "open": arm_override = 1.0
                        elif command == "close": arm_override = -1.0
                        elif command == "auto": arm_override = None
                if not running or restart:
                    break
                if not paused and not env.done and not args.initial:
                    action = model.predict(obs, deterministic=True)[0] if model else reference_action(env)
                    if arm_override is not None:
                        action = np.array(action, copy=True)
                        action[6:] = arm_override
                    obs, _, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        print(json.dumps({"episode": episode+1, "controller": "neural policy" if model else "training reference" if args.reference else "scripted demo", **info}), flush=True)
                viewer.arm_label = "AUTO" if arm_override is None else "MANUAL"
                frame = viewer.draw(env, paused)
                if writer and not paused:
                    writer.append_data(frame)
                if args.initial:
                    break
                if env.done and not paused:
                    terminal_frames += 1
                    if args.headless or terminal_frames > 45:
                        break
                if not args.headless:
                    clock.tick(30)
            episode += 1
        if args.snapshot and frame is not None:
            import imageio.v2 as imageio
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(args.snapshot, frame)
    finally:
        if writer: writer.close()
        viewer.close()
        env.close()


if __name__ == "__main__":
    main()
