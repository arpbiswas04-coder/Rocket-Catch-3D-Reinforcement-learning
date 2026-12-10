"""Scripted demonstration only. No trained 3D policy is bundled."""
import math
import numpy as np


def demo_action(env):
    opening = 1.0 if env.elapsed < 1.0 else -1.0
    if env.contacts.any():
        return np.array([-1, -1, -1, 0, 0, 0, -1, -1], dtype=np.float32)
    p, v, rotation = env.position, env.velocity, env.rotation
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1, 1)))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    height = p[2] - env.REST_Z
    target_vz = -min(2.0, max(0.2, height * 0.7))
    az = float(np.clip(2.5 * (target_vz - v[2]), -5, 10))
    ax, ay = np.clip(-0.8 * p[:2] - 1.8 * v[:2], -2, 2)
    desired_pitch = np.clip(ax / (9.81 + az), -0.15, 0.15)
    desired_roll = np.clip(-ay / (9.81 + az), -0.15, 0.15)
    angular_accel = np.array([12 * (desired_roll - roll), 12 * (desired_pitch - pitch), -4 * yaw]) - np.array([6, 6, 2]) * env.omega
    torque = env.model.body_inertia[env.rocket] * angular_accel
    force = float(np.clip(1200 * (9.81 + az) / max(0.8, rotation[2, 2]), 0, 30000))
    gimbals = np.clip(np.array([-torque[1], torque[0]]) / max(1, force * 3.8), -env.MAX_GIMBAL, env.MAX_GIMBAL)
    return np.array([2 * force / 30000 - 1] * 3 + list(gimbals / env.MAX_GIMBAL) +
                    [np.clip(torque[2] / 400, -1, 1), opening, opening], dtype=np.float32)
