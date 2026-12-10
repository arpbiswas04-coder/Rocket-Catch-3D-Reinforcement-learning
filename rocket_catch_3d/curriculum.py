"""Bounded start distributions and training-only rehearsal of easier starts."""
import math
import numpy as np

# Heights are above lug support height; angles are rotation-vector component
# bounds in degrees. These are proposed training ranges, not proven viability.
PROFILES = {
    "settle": dict(height=(.06, .18), offset=.015, fall=(0, .25), drift=.003,
                   tilt=math.degrees(.001), yaw=math.degrees(.001), spin=0, opening=.008),
    "descent": dict(height=(.25, .8), offset=.03, fall=(.1, .5), drift=.015,
                    tilt=.2, yaw=.2, spin=.005, opening=.04),
    "catch": dict(height=(.8, 1.6), offset=.06, fall=(.2, .8), drift=.03,
                  tilt=.5, yaw=1, spin=.01, opening=.12),
    "approach": dict(height=(4, 8), offset=.5, fall=(.5, 2), drift=.2,
                     tilt=5, yaw=8, spin=.05, opening=.35),
    "recovery": dict(height=(8, 18), offset=2, fall=(2, 6), drift=.6,
                     tilt=12, yaw=20, spin=.15, opening=.35),
    "inbound": dict(height=(40, 70), offset=25, radius=(12,25), fall=(3,6), drift=.5,
                    tilt=8, yaw=15, spin=.05, opening=.35, seconds=65),
    "distant": dict(height=(100, 160), offset=60, radius=(35,60), fall=(5,9), drift=1,
                    tilt=10, yaw=20, spin=.08, opening=.35, seconds=100),
}
STAGES = tuple(PROFILES)
DESCENDING_STAGES = ("inbound", "distant")


def sample_start(rng, stage, rest_z):
    profile = PROFILES[stage]
    bounds = np.radians([profile["tilt"], profile["tilt"], profile["yaw"]])
    rotation = rng.uniform(-bounds, bounds)
    angle = np.linalg.norm(rotation)
    quaternion = np.r_[math.cos(angle/2), rotation * (math.sin(angle/2)/angle if angle else .5)]
    result = {
        "position": [*rng.uniform(-profile["offset"], profile["offset"], 2),
                     rest_z + rng.uniform(*profile["height"])],
        "quaternion": quaternion,
        "velocity": [*rng.uniform(-profile["drift"], profile["drift"], 2),
                     -rng.uniform(*profile["fall"])],
        "angular_velocity": rng.uniform(-profile["spin"], profile["spin"], 3),
        "arm_opening": rng.uniform(0, profile["opening"]) if stage == "settle" else profile["opening"],
    }
    if "radius" in profile:
        # Approach the open side of the tower, not through its structure.
        bearing = rng.uniform(-math.pi/3, math.pi/3)
        radius = rng.uniform(*profile["radius"])
        result["position"][:2] = [radius*math.cos(bearing), radius*math.sin(bearing)]
    return result


def make_training_env(stage, rehearsal=0.2):
    # Keep evaluation/playback environments independent of training mixtures.
    from .env import TowerCatch3D

    class RehearsalEnv(TowerCatch3D):
        def __init__(self):
            super().__init__(stage=stage)
            self.selector = np.random.default_rng()

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.selector = np.random.default_rng(seed + 997)
            earlier = STAGES[:STAGES.index(stage)]
            self.stage = str(self.selector.choice(earlier)) if earlier and self.selector.random() < rehearsal else stage
            return super().reset(seed=seed, options=options)

    if stage not in STAGES or not 0 <= rehearsal <= 1:
        raise ValueError("Invalid training stage or rehearsal fraction")
    return RehearsalEnv()
