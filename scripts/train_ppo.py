import argparse
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

import flying_pet  # noqa: F401 - registers FlyingPet-v0
from flying_pet.disturbances import MousePerturbation
from flying_pet.envs import FlyingPetEnv
from flying_pet.hover import (
    HOVER_POSITION,
    RECOVERY_MODEL,
    HoverController,
    RecoveryPolicySpace,
)


class DisturbedHoverEnv(FlyingPetEnv):
    """Sample displaced states and held, off-center forces during flight."""

    def __init__(self):
        super().__init__(episode_step_limit=650, max_xy_distance=25.0, max_height=15.0)
        self.mouse_perturbation = MousePerturbation(self)

    def reset(self, **kwargs):
        _, info = super().reset(**kwargs)
        rng = self.np_random
        if rng.random() < 0.65:
            self.data.qpos[:2] += rng.uniform(-3.0, 3.0, size=2)
            self.data.qpos[2] = rng.uniform(0.75, 3.5)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            mujoco.mju_axisAngle2Quat(
                self.data.qpos[3:7], axis, rng.uniform(-2.7, 2.7)
            )
            self.data.qvel[:3] = rng.uniform([-4.0, -4.0, -2.0], [4.0, 4.0, 3.0])
            self.data.qvel[3:6] = rng.uniform(-6.0, 6.0, size=3)
            mujoco.mj_forward(self.model, self.data)

        direction = rng.uniform(-np.pi, np.pi)
        direction_xy = np.array([np.cos(direction), np.sin(direction)])
        self.push_start = int(rng.integers(60, 240))
        self.push_end = self.push_start + int(rng.integers(8, 65))
        force_xy = rng.uniform(3.0, 17.0) * direction_xy
        self.push_force = np.array([*force_xy, rng.uniform(-5.0, 7.0)])
        self.push_offset = rng.uniform(-0.14, 0.14, size=3)
        self.disturbance = rng.choice(
            ("push", "translate", "rotate", "none"), p=(0.25, 0.40, 0.20, 0.15)
        )
        self.drag_ramp = int(rng.integers(20, 65))
        self.drag_end = self.push_start + self.drag_ramp + int(rng.integers(3, 60))
        distance_xy = rng.uniform(0.5, 5.0) * direction_xy
        self.drag_translation = np.array([*distance_xy, rng.uniform(-0.45, 1.5)])
        self.drag_axis = np.array([*direction_xy, 0.0])
        self.drag_angle = rng.uniform(0.65, 2.05)
        return self._get_obs(), info

    def step(self, action):
        self.data.xfrc_applied[:] = 0.0
        if self.disturbance == "push":
            if self.push_start <= self.step_count < self.push_end:
                wrench = self.data.xfrc_applied[self.body_id]
                wrench[:3] = self.push_force
                rotation = self.data.xmat[self.body_id].reshape(3, 3)
                wrench[3:] = np.cross(rotation @ self.push_offset, self.push_force)
        elif self.disturbance in ("translate", "rotate"):
            if self.step_count == self.push_start:
                axis = self.drag_axis if self.disturbance == "rotate" else None
                self.mouse_perturbation.start(self.push_offset, axis)
            if self.push_start <= self.step_count < self.drag_end:
                fraction = min((self.step_count - self.push_start) / self.drag_ramp, 1.0)
                self.mouse_perturbation.apply(
                    fraction * self.drag_translation, fraction * self.drag_angle
                )

        observation, reward, terminated, truncated, info = super().step(action)
        # Bound the distance penalty so a few unavoidable crashes do not
        # dominate learning. Give a separate bonus for settled hover.
        position_error = observation[:3] - HOVER_POSITION
        reward = max(reward, -8.0) + 0.4 * np.exp(
            -16.0 * np.dot(position_error, position_error)
            - 4.0 * np.sum(observation[3:6] ** 2)
        )
        if terminated:
            reward -= 15.0
        return observation, float(reward), terminated, truncated, info


def initialize_recovery_policy(model, env, sample_count=64_000):
    """Warm-start the actor with recovery trajectories before PPO exploration."""
    teacher = HoverController(env.env)
    observations = np.empty((sample_count, *env.observation_space.shape), dtype=np.float32)
    actions = np.empty((sample_count, *env.action_space.shape), dtype=np.float32)
    observation, _ = env.reset()
    for index in range(sample_count):
        action = env.normalize_action(teacher(env.env._get_obs()))
        observations[index] = observation
        actions[index] = action
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            observation, _ = env.reset()

    inputs = torch.as_tensor(observations, device=model.device)
    targets = torch.as_tensor(actions, device=model.device)
    policy = model.policy
    optimizer = torch.optim.Adam(
        [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()],
        lr=1e-3,
    )
    for _ in range(24):
        for batch in torch.randperm(sample_count, device=model.device).split(256):
            features = policy.extract_features(inputs[batch])
            prediction = policy.action_net(policy.mlp_extractor.forward_actor(features))
            loss = (prediction - targets[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="PPO environment steps (default: 200000). Use 0 to save after initialization.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue training the selected hover or recovery checkpoint.",
    )
    parser.add_argument(
        "--recovery", action="store_true", help="Train with flight disturbances."
    )
    parser.add_argument(
        "--initialization",
        choices=("imitation", "random"),
        help="Initialize a recovery policy from demonstrations (default) or randomly.",
    )
    parser.add_argument("--output", type=Path, help="Use a custom checkpoint path.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.initialization and (not args.recovery or args.resume):
        parser.error("--initialization requires a new --recovery run.")
    if args.timesteps < 0:
        parser.error("--timesteps must be nonnegative.")

    default_path = RECOVERY_MODEL if args.recovery else Path("runs/ppo_hover/flying_pet_ppo.zip")
    model_path = args.output or default_path
    if model_path.suffix != ".zip":
        model_path = model_path.with_name(model_path.name + ".zip")
    run_dir = model_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.recovery:
        torch.set_num_threads(1)
        env = RecoveryPolicySpace(DisturbedHoverEnv())
        env.reset(seed=args.seed)
        settings = {
            "device": "cpu",
            "learning_rate": 3e-5,
            "gamma": 0.995,
            "gae_lambda": 0.97,
            "batch_size": 128,
            "policy_kwargs": {"net_arch": [96, 96], "log_std_init": -3.3},
        }
    else:
        env = gym.make("FlyingPet-v0")
        settings = {}
    try:
        if args.resume:
            model = PPO.load(model_path, env=env, tensorboard_log=str(run_dir), verbose=1)
        else:
            model = PPO(
                "MlpPolicy",
                env,
                tensorboard_log=str(run_dir),
                verbose=1,
                seed=args.seed,
                **settings,
            )
            if args.recovery and args.initialization != "random":
                initialize_recovery_policy(model, env)
        if args.timesteps:
            model.learn(total_timesteps=args.timesteps, reset_num_timesteps=not args.resume)
        model.save(model_path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
