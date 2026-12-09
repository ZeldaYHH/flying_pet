"""Run the interactive FlyingPet simulation with macOS mjpython."""

import argparse
from pathlib import Path

from flying_pet.envs.flying_pet_env import FlyingPetEnv
from flying_pet.hover import RECOVERY_MODEL, HoverController, load_recovery_policy


def main():
    parser = argparse.ArgumentParser()
    controller_options = parser.add_mutually_exclusive_group()
    controller_options.add_argument(
        "--controller", action="store_true", help="Use the geometric position controller."
    )
    controller_options.add_argument(
        "--policy", type=Path, help="Use the specified PPO recovery checkpoint."
    )
    args = parser.parse_args()

    checkpoint = args.policy or Path(__file__).resolve().parent / RECOVERY_MODEL
    if args.policy is not None and not checkpoint.is_file():
        parser.error(f"Recovery checkpoint does not exist: {checkpoint}")

    env = FlyingPetEnv(
        render_mode="human",
        episode_step_limit=float("inf"),
        max_xy_distance=None,
        max_height=None,
    )
    try:
        if not args.controller and checkpoint.is_file():
            controller = load_recovery_policy(env, checkpoint)
            print(f"PPO recovery policy loaded from {checkpoint}", flush=True)
        else:
            controller = HoverController(env)
            print("Using geometric position controller", flush=True)

        obs, _ = env.reset()
        env.render()
        while env.viewer.is_running():
            obs, _, terminated, truncated, _ = env.step(controller(obs))
            if terminated or truncated:
                if terminated:
                    print("Flight crossed the floor. Resetting to hover.", flush=True)
                obs, _ = env.reset()
                env.render()
    finally:
        env.close()


if __name__ == "__main__":
    main()
