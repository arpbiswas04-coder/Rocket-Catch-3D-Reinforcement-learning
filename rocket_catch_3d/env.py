"""Six-degree-of-freedom booster and a shared-carriage, hinged-arm catch tower.

Concept prototype, not a scale model of SpaceX hardware. Constant booster mass.
"""
from pathlib import Path
import math
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from .curriculum import STAGES, PROFILES, DESCENDING_STAGES, sample_start


class TowerCatch3D(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}
    DT = 1 / 30
    SUBSTEPS = 8
    ARM_Z = 12.0
    REST_Z = 12.0 + 0.18 + 0.12 - 2.5
    MAX_ENGINE = 10000.0
    MAX_GIMBAL = math.radians(12)
    ENGINE_POINTS = np.array([[0.35, 0, -3.8], [-0.175, 0.303, -3.8], [-0.175, -0.303, -3.8]])

    def __init__(self, render_mode=None, max_seconds=None, stage="demo"):
        super().__init__()
        if stage not in ("demo", *STAGES):
            raise ValueError("Unknown 3D training stage")
        self.stage = stage
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("scene.xml")))
        self.data = mujoco.MjData(self.model)
        self.rocket = self.model.body("booster").id
        self.flight_q = int(self.model.joint("flight").qposadr[0])
        self.flight_v = int(self.model.joint("flight").dofadr[0])
        self.hinge_q = [int(self.model.joint(name).qposadr[0]) for name in ("left_hinge", "right_hinge")]
        self.hinge_v = [int(self.model.joint(name).dofadr[0]) for name in ("left_hinge", "right_hinge")]
        self.lugs = [self.model.geom(name).id for name in ("left_lug", "right_lug")]
        self.rails = [self.model.geom(name).id for name in ("left_rail", "right_rail")]
        self.hull = self.model.geom("hull").id
        self.rocket_geoms = {self.hull, *self.lugs}
        self.action_space = spaces.Box(-1, 1, (8,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (27,), dtype=np.float32)
        self._max_seconds = max_seconds
        self.max_steps = round((max_seconds or PROFILES.get(stage, {}).get("seconds", 25)) / self.DT)
        self.render_mode = render_mode
        self.viewer = None

    @property
    def position(self):
        return self.data.xpos[self.rocket].copy()

    @property
    def rotation(self):
        return self.data.xmat[self.rocket].reshape(3, 3).copy()

    @property
    def velocity(self):
        return self.data.qvel[self.flight_v:self.flight_v + 3].copy()

    @property
    def omega(self):
        # MuJoCo free-joint angular velocity is expressed in body coordinates.
        return self.data.qvel[self.flight_v + 3:self.flight_v + 6].copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.max_steps = round((self._max_seconds or PROFILES.get(self.stage, {}).get("seconds", 25)) / self.DT)
        mujoco.mj_resetData(self.model, self.data)
        options = dict(options or {})
        if self.stage != "demo":
            options = {**sample_start(self.np_random, self.stage, self.REST_Z), **options}
        self.data.qpos[self.hinge_q] = options.get("arm_opening", 0.35)
        self.data.ctrl[:] = self.data.qpos[self.hinge_q]
        position = options.get("position", [self.np_random.uniform(-0.04, 0.04),
                                            self.np_random.uniform(-0.04, 0.04), self.REST_Z + 5.5])
        self.data.qpos[self.flight_q:self.flight_q + 3] = position
        self.data.qpos[self.flight_q + 3:self.flight_q + 7] = options.get("quaternion", [1, 0, 0, 0])
        self.data.qvel[self.flight_v:self.flight_v + 3] = options.get("velocity", [0, 0, -0.3])
        self.data.qvel[self.flight_v+3:self.flight_v+6] = options.get("angular_velocity", [0, 0, 0])
        self.throttles = np.zeros(3)
        self.gimbal = np.zeros(2)
        self.contacts = np.zeros(2, dtype=bool)
        self.hold = self.elapsed = 0.0
        self.steps = 0
        self.failure = ""
        self.done = False
        self.previous_contacts = np.zeros(2, dtype=bool)
        mujoco.mj_forward(self.model, self.data)
        self.minimum_altitude = float(self.position[2])
        self.max_reascent = self.upward_distance = self.upward_seconds = 0.0
        self._upward_streak = 0.0
        self.ever_contact = False
        self.approach_reascent = 0.0
        self.last_potential = self._potential()
        return self._obs(), self._info()

    def _potential(self):
        p = self.position - [0, 0, self.REST_Z]
        return -2 * np.linalg.norm(p) - 0.3 * np.linalg.norm(self.velocity) - 4 * (1 - self.rotation[2, 2])

    @property
    def thrust_direction_world(self):
        direction = np.array([math.sin(self.gimbal[0]), math.sin(self.gimbal[1]), 1.0])
        return self.rotation @ (direction / np.linalg.norm(direction))

    def _obs(self):
        return np.concatenate([
            (self.position - [0, 0, self.REST_Z]) / 10,
            self.data.qpos[self.flight_q + 3:self.flight_q + 7],
            self.velocity / 5, self.omega / 2, self.throttles,
            self.gimbal / self.MAX_GIMBAL,
            self.data.qpos[self.hinge_q] / 0.35, self.data.qvel[self.hinge_v],
            self.contacts.astype(float), [self.hold, self.steps / self.max_steps, self.rotation[2, 2]],
        ]).astype(np.float32)

    def _info(self):
        return {"is_success": self.hold >= 1 and not self.failure,
                "reason": self.failure or ("caught" if self.hold >= 1 else "flying"),
                "support_seconds": self.hold, "contacts": self.contacts.astype(int).tolist(),
                "elapsed_seconds": self.elapsed, "stage": self.stage,
                "max_reascent_m": self.max_reascent, "upward_distance_m": self.upward_distance,
                "upward_seconds": self.upward_seconds,
                "approach_reascent_m": self.approach_reascent,
                "simulation": "3D constant-mass prototype"}

    def _inspect_contacts(self, incoming_speed):
        self.contacts[:] = False
        for contact in self.data.contact:
            if contact.dist > 0.003:
                continue
            pair = {int(contact.geom1), int(contact.geom2)}
            for side in range(2):
                if pair == {self.lugs[side], self.rails[side]}:
                    self.contacts[side] = True
            if pair & self.rocket_geoms and not any(pair == {self.lugs[i], self.rails[i]} for i in range(2)):
                # Ignore pairs entirely within the booster (normally filtered by MuJoCo).
                if not pair <= self.rocket_geoms:
                    self.failure = "booster / structure collision"
        if np.any(self.contacts & ~self.previous_contacts) and incoming_speed > 2.5:
            self.failure = "hard catch"
        self.previous_contacts = self.contacts.copy()

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset after an episode ends")
        action = np.asarray(action, dtype=float)
        if action.shape != (8,) or not np.isfinite(action).all():
            raise ValueError("Expected eight finite actions")
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = (action[6:8] + 1) * 0.175
        targets = (action[:3] + 1) / 2
        sub_dt = self.model.opt.timestep
        for _ in range(self.SUBSTEPS):
            self.throttles += (targets - self.throttles) * (1 - math.exp(-sub_dt / 0.12))
            self.gimbal += np.clip(action[3:5] * self.MAX_GIMBAL - self.gimbal, -sub_dt * 1.5, sub_dt * 1.5)
            self.data.qfrc_applied[:] = 0
            rotation = self.rotation
            direction = np.array([math.sin(self.gimbal[0]), math.sin(self.gimbal[1]), 1.0])
            direction /= np.linalg.norm(direction)
            for throttle, point in zip(self.throttles, self.ENGINE_POINTS):
                force = rotation @ direction * (throttle * self.MAX_ENGINE)
                location = self.position + rotation @ point
                mujoco.mj_applyFT(self.model, self.data, force, np.zeros(3), location, self.rocket, self.data.qfrc_applied)
            mujoco.mj_applyFT(self.model, self.data, np.zeros(3), rotation @ np.array([0, 0, action[5] * 400]),
                             self.position, self.rocket, self.data.qfrc_applied)
            incoming_speed = float(np.linalg.norm(self.velocity))
            previous_z = float(self.position[2])
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self._inspect_contacts(incoming_speed)
            self._track_descent(previous_z, sub_dt)
        self.steps += 1
        self.elapsed = self.steps * self.DT
        thrust = float(self.throttles.sum() * self.MAX_ENGINE)
        stable = (self.contacts.all() and np.linalg.norm(self.velocity) < 0.2 and
                  np.linalg.norm(self.omega) < 0.1 and self.rotation[2, 2] > math.cos(0.08) and
                  thrust < 0.05 * 1200 * 9.81)
        previous_hold = self.hold
        self.hold = self.hold + self.DT if stable else 0.0
        p = self.position
        lateral_limit, ceiling = (100, 220) if self.stage in DESCENDING_STAGES else (15, 35)
        if abs(p[0]) > lateral_limit or abs(p[1]) > lateral_limit or p[2] < 3 or p[2] > ceiling or self.rotation[2, 2] < 0.4:
            self.failure = self.failure or "outside flight envelope"
        potential = self._potential()
        reward = float(potential - self.last_potential - 0.03 - 0.005 * self.throttles.sum())
        if self.stage != "demo":
            # Dense guidance for exploration; actual collision/support rules below
            # remain the only way to terminate with a successful catch.
            height = max(0.0, p[2] - self.REST_Z)
            desired_vz = -min(1.5, 0.8 * height)
            reward -= 0.04 * min(5.0, np.linalg.norm(p[:2]) / 0.2)
            reward -= 0.03 * min(5.0, np.linalg.norm(self.velocity[:2]) / 0.5)
            reward -= 0.03 * min(5.0, abs(self.velocity[2] - desired_vz))
            reward -= 0.04 * min(5.0, np.linalg.norm(self.rotation - np.eye(3)) / 0.1)
            reward -= 0.02 * min(5.0, np.linalg.norm(self.omega) / 0.2)
            if height < 2.0:
                reward -= 0.04 * float(np.mean(self.data.qpos[self.hinge_q] / 0.35))
            if self.contacts.all():
                # Continuous feedback toward engine shutdown once supported;
                # merely resting on the arms with thrust is still not success.
                reward -= 0.5 * min(2.0, thrust / (1200 * 9.81))
            # Progress toward completing support, not a repeatable contact bonus.
            # Losing stable support reverses previously awarded progress.
            reward += 0.25 * (self.hold - previous_hold) / self.DT
            if self.stage in DESCENDING_STAGES:
                reward -= 2.0 * max(0.0, float(self.velocity[2]))
        self.last_potential = potential
        success = self.hold >= 1 and not self.failure
        terminated = bool(self.failure or success)
        truncated = self.steps >= self.max_steps and not terminated
        reward += 250 if success else -100 if self.failure else -25 if truncated else 0
        self.done = terminated or truncated
        info = self._info()
        if truncated:
            info["reason"] = "time limit"
        return self._obs(), reward, terminated, truncated, info

    def _track_descent(self, previous_z, dt):
        z = float(self.position[2])
        self.ever_contact = self.ever_contact or bool(self.contacts.any())
        # Ignore small contact settling, but still detect a substantial lift-off.
        airborne = not self.contacts.any()
        self.minimum_altitude = min(self.minimum_altitude, z)
        if airborne:
            self.max_reascent = max(self.max_reascent, z-self.minimum_altitude)
            if not self.ever_contact:
                self.approach_reascent = max(self.approach_reascent, z-self.minimum_altitude)
            self.upward_distance += max(0.0, z-previous_z)
            climbing = self.velocity[2] > .15
            self.upward_seconds += dt if climbing else 0.0
            self._upward_streak = self._upward_streak + dt if climbing else 0.0
            if self.stage in DESCENDING_STAGES and (self.max_reascent > .25 or self._upward_streak > .5):
                self.failure = self.failure or ("post-contact rise" if self.ever_contact else "re-ascent during approach")
        else:
            self._upward_streak = 0.0

    def render(self):
        from .viewer import SoftwareViewer
        if self.viewer is None:
            self.viewer = SoftwareViewer(window=self.render_mode == "human")
        return self.viewer.draw(self)

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None
