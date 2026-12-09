"""Position-hold controller and input/output transforms for the learned policy."""

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


RECOVERY_MODEL = Path("runs/ppo_recovery/flying_pet_ppo.zip")
HOVER_POSITION = np.array([0.0, 0.0, 1.0])


def body_rotation(observation):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.ascontiguousarray(observation[6:10], dtype=float))
    return matrix.reshape(3, 3)


class HoverController:
    """Convert position and velocity errors into bounded body-frame controls."""

    def __init__(self, env):
        self.mass = env.model.body_mass[env.body_id]
        self.gravity = -env.model.opt.gravity[2]
        self.low = env.action_space.low
        self.high = env.action_space.high

    def __call__(self, observation):
        position_error = observation[:3] - HOVER_POSITION
        velocity = observation[3:6]
        rotation = body_rotation(observation)
        angular_velocity = observation[10:13]

        vertical_acceleration = self.gravity + np.clip(
            -5.5 * position_error[2] - 4.0 * velocity[2], -6.0, 7.2
        )
        # Reserve thrust for altitude before assigning horizontal acceleration.
        max_acceleration = self.high[0] / self.mass
        horizontal_limit = min(
            7.5, np.sqrt(max(max_acceleration**2 - vertical_acceleration**2, 0.0))
        )
        horizontal_acceleration = -2.3 * position_error[:2] - 3.0 * velocity[:2]
        horizontal_speedup = np.linalg.norm(horizontal_acceleration)
        if horizontal_speedup > horizontal_limit:
            horizontal_acceleration *= horizontal_limit / horizontal_speedup

        desired_acceleration = np.array([*horizontal_acceleration, vertical_acceleration])
        desired_in_body = rotation.T @ desired_acceleration
        # Use the rotation angle as well as its axis so steep tilts retain a
        # strong correction. At exactly 180 degrees, either roll direction works.
        axis = np.array([-desired_in_body[1], desired_in_body[0], 0.0])
        sine_scaled = np.linalg.norm(axis)
        angle = np.arctan2(sine_scaled, desired_in_body[2])
        if sine_scaled > 1e-8:
            attitude_error = axis * (angle / sine_scaled)
        else:
            attitude_error = np.array([angle, 0.0, 0.0])
        torque = 6.0 * attitude_error - 0.42 * angular_velocity
        thrust = self.mass * desired_in_body[2]
        # When losing altitude, use the available vertical component to brake
        # the fall as soon as the thrust axis points sufficiently upward.
        upright = rotation[2, 2]
        if upright > 0.25:
            upright_rate = (
                rotation[2, 0] * angular_velocity[1]
                - rotation[2, 1] * angular_velocity[0]
            )
            lift_loss = np.clip(-0.25 * upright_rate - 0.25, 0.0, 1.0)
            altitude_priority = np.clip(
                -2.0 * position_error[2] - 0.45 * velocity[2] + lift_loss, 0.0, 1.0
            )
            altitude_thrust = min(
                self.high[0], self.mass * (vertical_acceleration + 4.0 * lift_loss) / upright
            )
            thrust += altitude_priority * max(altitude_thrust - thrust, 0.0)
        return np.clip([thrust, *torque], self.low, self.high)


class RecoveryPolicySpace(gym.Wrapper):
    """Scale controls and express state relative to the body and hover point."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(-np.inf, np.inf, (14,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.action_center = (env.action_space.high + env.action_space.low) / 2
        self.action_scale = (env.action_space.high - env.action_space.low) / 2

    @staticmethod
    def observation(observation):
        rotation = body_rotation(observation)
        position_error = observation[:3] - HOVER_POSITION
        velocity = observation[3:6]
        return np.concatenate(
            [
                rotation.T @ position_error / 3.0,
                rotation.T @ velocity / 5.0,
                rotation[2],
                observation[10:13] / 10.0,
                [position_error[2], velocity[2] / 5.0],
            ],
            dtype=np.float32,
        )

    def action(self, action):
        return self.action_center + self.action_scale * np.clip(action, -1.0, 1.0)

    def normalize_action(self, action):
        return (action - self.action_center) / self.action_scale

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self.observation(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(
            self.action(action)
        )
        return self.observation(observation), reward, terminated, truncated, info


def load_recovery_policy(env, checkpoint):
    from stable_baselines3 import PPO

    model = PPO.load(checkpoint, device="cpu")
    policy_space = RecoveryPolicySpace(env)

    def predict(observation):
        action, _ = model.predict(policy_space.observation(observation), deterministic=True)
        return policy_space.action(action)

    return predict
