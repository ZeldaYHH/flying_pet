# FlyingPet

FlyingPet is a minimal quadrotor-like reinforcement learning environment built
with [Gymnasium](https://gymnasium.farama.org/) and
[MuJoCo](https://mujoco.org/). It models a free rigid body controlled by total
thrust and body torques, with a simple hover task at `z = 1.0`.

The repository also includes a small
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/) PPO training
example.

## Features

- Gymnasium environment registered as `FlyingPet-v0`
- MuJoCo free-body dynamics with a lightweight quadrotor model
- Continuous thrust and torque control
- Hover reward based on position, velocity, angular velocity, and attitude
- PPO training and evaluation scripts
- Human and RGB-array rendering modes

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/ZeldaYHH/flying_pet.git
cd flying_pet

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To inspect training progress with TensorBoard, install it separately:

```bash
python -m pip install tensorboard
```

## Quick Start

Importing `flying_pet` registers the environment with Gymnasium:

```python
import gymnasium as gym
import flying_pet

env = gym.make("FlyingPet-v0")
observation, info = env.reset(seed=0)

action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)

env.close()
```

Run the random-action smoke test:

```bash
python -m scripts.test_env
```

The script runs 200 steps and prints each observation and reward.

## Environment

### Observation

The observation is a 13-element `float32` vector:

| Indices | Quantity | Size |
| --- | --- | ---: |
| `0:3` | Position `[x, y, z]` | 3 |
| `3:6` | Linear velocity `[vx, vy, vz]` | 3 |
| `6:10` | Quaternion `[w, x, y, z]` | 4 |
| `10:13` | Angular velocity `[wx, wy, wz]` | 3 |

### Action

The action is a 4-element `float32` vector:

| Index | Control | Range |
| ---: | --- | ---: |
| `0` | Total thrust | `[0, 20]` |
| `1` | Roll torque | `[-2, 2]` |
| `2` | Pitch torque | `[-2, 2]` |
| `3` | Yaw torque | `[-1, 1]` |

Actions are clipped to these limits. MuJoCo site actuators apply thrust and
torques in the body frame at every physics substep. Viewer mouse forces are
applied separately as external forces and torques.

### Reward

The reward encourages the body to hover near the origin at `z = 1.0`, remain
upright, and move slowly:

```text
reward = 1
         - 2.00 * (z - 1)^2
         - 0.50 * ||position_xy||^2
         - 0.10 * ||linear_velocity||^2
         - 0.05 * ||angular_velocity||^2
         + 0.50 * upright
```

An episode terminates when the body falls below the floor, rises above
`z = 5`, or moves more than 5 units from the origin in the horizontal plane.
It is truncated after 500 steps.

## Train PPO

The training script uses Stable-Baselines3 PPO with `MlpPolicy`. The default
model is intentionally small:

| Component | Architecture |
| --- | --- |
| Policy network | `13 -> 64 -> 64 -> 4` |
| Value network | `13 -> 64 -> 64 -> 1` |
| Hidden activation | `Tanh` |

The policy and value networks use separate hidden layers. Start training with:

```bash
python -m scripts.train_ppo
```

It trains for 200,000 timesteps and saves the model to:

```text
runs/ppo_hover/flying_pet_ppo.zip
```

Training outputs are ignored by Git and remain local.

Launch TensorBoard in another terminal:

```bash
tensorboard --logdir runs/ppo_hover
```

## Evaluate

Evaluate the saved model for one deterministic episode:

```bash
python -m scripts.evaluate_policy
```

The script prints the total reward and final observation. Enable optional
MuJoCo rendering with:

```bash
python -m scripts.evaluate_policy --render
```

## Recover from mouse drags

On macOS, start the interactive viewer from the repository directory:

```bash
.venv/bin/mjpython flying_pet_manual_viewer.py
```

Double-click the vehicle, hold **Ctrl**, and drag to apply a perturbation.
Release the mouse to let it recover toward `(0, 0, 1)`. Press **R** to reset.
Crossing the floor reports a crash and resets the simulation.

The viewer loads the PPO recovery checkpoint from
`runs/ppo_recovery/flying_pet_ppo.zip` when available. Pass `--controller` to
compare with the geometric position-hold controller, which is also available
before training. Use `--policy PATH` to load a specific recovery checkpoint.

```bash
.venv/bin/python -m scripts.train_ppo --recovery --timesteps 131072
.venv/bin/python -m scripts.test_recovery
```

Recovery training starts with position-hold demonstrations and fine-tunes the
network with Stable-Baselines3 PPO. Episodes include displaced and tilted initial
states, held off-center forces, and native MuJoCo translation and rotation
drags. Recovery checkpoints are separate from the basic hover model in
`runs/ppo_hover`.

The benchmark replays fixed mouse perturbations and measures time from release
until the vehicle stays within 0.25 m of the hover point with low velocity and
tilt for 0.5 seconds. A sustained rotation or downward drag can exhaust the
thrust and torque available at the starting altitude and cause a crash.

To compare training methods with the same 72 seeded drags, train the two
additional checkpoints and evaluate each policy:

```bash
.venv/bin/python -m scripts.train_ppo --recovery --timesteps 0 \
  --output runs/ppo_recovery/imitation_only.zip
.venv/bin/python -m scripts.train_ppo --recovery --initialization random --timesteps 131072 \
  --output runs/ppo_recovery/ppo_from_scratch.zip
.venv/bin/python -m scripts.test_recovery --randomized
.venv/bin/python -m scripts.test_recovery --randomized --policy runs/ppo_recovery/imitation_only.zip
.venv/bin/python -m scripts.test_recovery --randomized --policy runs/ppo_recovery/ppo_from_scratch.zip
```

With training seed 42, imitation alone and imitation plus PPO both recovered
from 47 of 48 translations and 21 of 24 rotations. PPO from random initialization
recovered from 0 of 72 drags with the same PPO hyperparameters and training
budget. These counts describe one training seed and one evaluation suite.

## Project Structure

```text
.
|-- flying_pet/
|   |-- __init__.py
|   |-- disturbances.py
|   |-- hover.py
|   `-- envs/
|       |-- __init__.py
|       `-- flying_pet_env.py
|-- scripts/
|   |-- evaluate_policy.py
|   |-- test_env.py
|   |-- test_recovery.py
|   `-- train_ppo.py
|-- flying_pet_manual_viewer.py
|-- LICENSE
|-- README.md
`-- requirements.txt
```

## License

This project is available under the [MIT License](LICENSE).
