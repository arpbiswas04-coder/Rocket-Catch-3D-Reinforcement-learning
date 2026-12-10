"""Check the local 3D installation without starting a training run."""
import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from pathlib import Path
import sys
import numpy as np
import torch
import imageio_ffmpeg
from stable_baselines3 import PPO
from rocket_catch_3d import TowerCatch3D
from rocket_catch_3d.viewer import SoftwareViewer


def main():
    assert sys.prefix != sys.base_prefix, "Use .venv/Scripts/python.exe"
    torch.set_num_threads(1)
    env = TowerCatch3D(stage="inbound")
    viewer = SoftwareViewer()
    try:
        obs, _ = env.reset(seed=130000)
        for name in ("inbound", "approach", "recovery", "short-catch"):
            model = PPO.load(Path(__file__).parent / "models" / (name + ".zip"), device="cpu")
            action, _ = model.predict(obs, deterministic=True)
            assert env.action_space.contains(action), name
        initial_z = env.position[2]
        obs, _, _, _, _ = env.step(np.array([-1.,-1.,-1.,0.,0.,0.,1.,1.]))
        assert env.position[2] < initial_z
        assert env.observation_space.contains(obs)
        assert viewer.draw(env).shape == (820,1360,3)
        assert Path(imageio_ffmpeg.get_ffmpeg_exe()).is_file()
    finally:
        viewer.close()
        env.close()
    print("PASS: four retained policies load/predict; 3D physics, viewer and video encoder work.")
    print("No training was started.")
    print("Python:", sys.executable)


if __name__ == "__main__":
    main()
