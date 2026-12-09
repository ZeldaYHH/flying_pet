"""Compare hover controllers using MuJoCo's native mouse perturbation forces."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flying_pet.disturbances import MousePerturbation
from flying_pet.envs import FlyingPetEnv
from flying_pet.hover import (
    HOVER_POSITION,
    RECOVERY_MODEL,
    HoverController,
    body_rotation,
    load_recovery_policy,
)


@dataclass(frozen=True)
class Drag:
    name: str
    translation: tuple[float, float, float]
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angle_degrees: float = 0.0
    rotation_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    ramp_seconds: float = 0.35
    hold_seconds: float = 0.45
    expect_recovery: bool = True


DRAGS = (
    Drag("short horizontal", (0.4, 0.0, 0.0), hold_seconds=0.06),
    Drag("large horizontal", (3.5, 0.0, 0.0)),
    Drag("off-center diagonal", (2.4, -2.0, 0.1), point=(0.18, 0.10, 0.0)),
    Drag("long horizontal", (-5.5, 1.0, 0.0), ramp_seconds=0.7, hold_seconds=1.4),
    Drag("upward and sideways", (-2.2, 0.5, 1.6), point=(0.1, 0.0, 0.0)),
    Drag("brief roll", (0.0, 0.0, 0.0), angle_degrees=100.0, hold_seconds=0.08),
    Drag(
        "sustained roll", (0.0, 0.0, 0.0), angle_degrees=120.0, hold_seconds=0.22,
        expect_recovery=False,
    ),
)


def randomized_drags(seed):
    rng = np.random.default_rng(seed)
    drags = []
    for index in range(48):
        direction = rng.uniform(-np.pi, np.pi)
        xy = rng.uniform(0.8, 5.3) * np.array([np.cos(direction), np.sin(direction)])
        drags.append(Drag(
            f"translate {index}", (*xy, rng.uniform(-0.35, 1.3)),
            point=tuple(rng.uniform(-0.14, 0.14, size=3)),
            ramp_seconds=rng.uniform(0.25, 0.75),
            hold_seconds=rng.uniform(0.08, 1.25),
        ))
    for index in range(24):
        direction = rng.uniform(-np.pi, np.pi)
        drags.append(Drag(
            f"rotate {index}", (0.0, 0.0, 0.0),
            angle_degrees=rng.uniform(60.0, 115.0),
            rotation_axis=(np.cos(direction), np.sin(direction), 0.0),
            ramp_seconds=rng.uniform(0.25, 0.50),
            hold_seconds=rng.uniform(0.02, 0.20),
        ))
    return drags


def original_controller(env):
    weight = -env.model.opt.gravity[2] * env.model.body_mass[env.body_id]

    def predict(obs):
        up = body_rotation(obs)[2]
        torque = 3.0 * np.cross([0.0, 0.0, 1.0], up) - 0.35 * obs[10:13]
        thrust = (weight + 8.0 * (1.0 - obs[2]) - 5.0 * obs[5]) / max(up[2], 0.5)
        return np.array([thrust, *torque])

    return predict


def simulate_drag(env, controller, drag):
    obs, _ = env.reset()
    data = env.data
    perturb = MousePerturbation(env)
    rotation_axis = np.asarray(drag.rotation_axis) if drag.angle_degrees else None
    perturb.start(drag.point, rotation_axis)
    translation = np.asarray(drag.translation)
    angle = np.deg2rad(drag.angle_degrees)
    release = drag.ramp_seconds + drag.hold_seconds
    settle_start = None
    peak_distance = 0.0
    peak_force = 0.0
    minimum_height = float(obs[2])

    while data.time < release + 8.0:
        data.xfrc_applied[:] = 0.0
        if data.time < release:
            fraction = min(data.time / drag.ramp_seconds, 1.0)
            perturb.apply(fraction * translation, fraction * angle)
            peak_force = max(peak_force, np.linalg.norm(data.xfrc_applied[env.body_id, :3]))

        obs, _, terminated, _, _ = env.step(controller(obs))
        distance = np.linalg.norm(obs[:3] - HOVER_POSITION)
        peak_distance = max(peak_distance, distance)
        minimum_height = min(minimum_height, float(obs[2]))
        if terminated:
            return "floor", peak_distance, peak_force, minimum_height

        settled = (
            distance <= 0.25 and np.linalg.norm(obs[3:6]) <= 0.25
            and body_rotation(obs)[2, 2] >= np.cos(np.deg2rad(12.0))
            and np.linalg.norm(obs[10:13]) <= 0.5
        )
        if data.time < release or not settled:
            settle_start = None
        elif settle_start is None:
            settle_start = data.time
        elif data.time - settle_start >= 0.5:
            return settle_start - release, peak_distance, peak_force, minimum_height

    return "timeout", peak_distance, peak_force, minimum_height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, help="Evaluate a specific recovery checkpoint.")
    parser.add_argument("--randomized", action="store_true", help="Report outcomes across 72 drags.")
    parser.add_argument("--seed", type=int, default=20261209, help="Seed for randomized drags.")
    args = parser.parse_args()
    checkpoint = args.policy or RECOVERY_MODEL
    if args.policy is not None and not checkpoint.is_file():
        parser.error(f"Recovery checkpoint does not exist: {checkpoint}")

    env = FlyingPetEnv(episode_step_limit=2000, max_xy_distance=None, max_height=None)
    try:
        controllers = {"original": original_controller(env), "geometric": HoverController(env)}
        if checkpoint.is_file():
            controllers["network"] = load_recovery_policy(env, checkpoint)
        else:
            print(f"Recovery checkpoint unavailable at {checkpoint}")

        drags = randomized_drags(args.seed) if args.randomized else DRAGS
        failures = []
        for name, controller in controllers.items():
            translations = rotations = 0
            for drag in drags:
                result, distance, force, height = simulate_drag(env, controller, drag)
                recovered = isinstance(result, float)
                if args.randomized:
                    if recovered and drag.angle_degrees:
                        rotations += 1
                    elif recovered:
                        translations += 1
                    continue

                label = f"{result:.2f}s" if recovered else result
                print(
                    f"{name:9s} {drag.name:20s} {label:7s} "
                    f"drift={distance:.2f}m force={force:.1f}N min_height={height:.2f}m"
                )
                if name != "original" and drag.expect_recovery and not recovered:
                    failures.append(f"{name} {drag.name}: {label}")
            if args.randomized:
                translation_count = sum(drag.angle_degrees == 0 for drag in drags)
                rotation_count = len(drags) - translation_count
                print(f"{name:9s} translation={translations}/{translation_count} "
                      f"rotation={rotations}/{rotation_count}")
        if failures:
            raise SystemExit("Recovery regression: " + ", ".join(failures))
    finally:
        env.close()


if __name__ == "__main__":
    main()
