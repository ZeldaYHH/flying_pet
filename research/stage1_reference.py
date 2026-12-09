"""Runnable stage-one acceptance reference, separate from the training environment."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from flying_pet.envs.flying_pet_env import MODEL_XML


SPEC = json.loads(Path(__file__).with_name("stage1_plant_spec.json").read_text())
GEOMETRY = SPEC["source_geometry"]
ACTUATOR = SPEC["actuator"]
TIMING = SPEC["time"]
RECOVERY = SPEC["contact_and_recovery"]
ACCEPTANCE = SPEC["acceptance"]
CONTROL_STEP = TIMING["control_step_s"]
GRAVITY = np.array(SPEC["reference_frames"]["gravity_world_m_s2"])
HOVER_TARGET = np.array(RECOVERY["target_position_world_m"])
MAX_THRUST = np.array(ACTUATOR["nominal_per_rotor_max_thrust_N"], dtype=float)
MIXER = np.array(ACTUATOR["mixer"], dtype=float)
WRENCH_SCALE = np.array([20.0, 1.75, 1.75, 0.15])
HOVER_RPM = np.sqrt(-GEOMETRY["mass_kg"] * GRAVITY[2] / MAX_THRUST.sum())
BAD_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
    mujoco.mjtWarning.mjWARN_BADCTRL,
    mujoco.mjtWarning.mjWARN_INERTIA,
)


def advance_motor(speed, command, rise_s, fall_s, thrust_limit, dt):
    """Return normalized end speeds and mean rotor thrust over one substep."""
    tau = np.where(command > speed, rise_s, fall_s)
    has_lag = tau > 0.0
    s_next = command.copy()
    mean_square = command ** 2
    target = command[has_lag]
    delta = speed[has_lag] - target
    a = dt / tau[has_lag]
    s_next[has_lag] = target + delta * np.exp(-a)
    phi_a = -np.expm1(-a) / a
    phi_2a = -np.expm1(-2.0 * a) / (2.0 * a)
    mean_square[has_lag] = target ** 2 + 2.0 * target * delta * phi_a + delta ** 2 * phi_2a
    return s_next, thrust_limit * np.clip(mean_square, 0.0, 1.0)


def normalized_command(command):
    command = np.asarray(command, dtype=float)
    if command.shape != (4,) or not np.isfinite(command).all():
        raise ValueError("Provide four finite motor commands in front, back, left, right order")
    return np.clip(command, 0.0, 1.0)


def allocate_nominal(wrench):
    """Small box least-squares reference for the common virtual-wrench interface."""
    matrix = MIXER / WRENCH_SCALE[:, None]
    target = np.asarray(wrench, dtype=float) / WRENCH_SCALE
    best_cost = np.inf
    best_force = np.zeros(4)
    # Each rotor can be free or fixed to one of its two bounds.
    for active in itertools.product((-1, 0, 1), repeat=4):
        active = np.array(active)
        free = active == 0
        force = np.where(active == 1, MAX_THRUST, 0.0)
        if free.any():
            force[free] = np.linalg.lstsq(matrix[:, free], target - matrix @ force, rcond=None)[0]
        if np.any(force < -1e-9) or np.any(force > MAX_THRUST + 1e-9):
            continue
        force = np.clip(force, 0.0, MAX_THRUST)
        cost = np.sum((matrix @ force - target) ** 2)
        if cost < best_cost:
            best_force, best_cost = force, cost
    return np.sqrt(best_force / MAX_THRUST)


def candidate_commands(base_wrench, previous_sent_command):
    weight = GEOMETRY["mass_kg"] * -GRAVITY[2]
    arm = ACTUATOR["rotor_centers_body_m"][0][1]
    lift = 0.15 * weight
    moment = 0.15 * weight * arm
    deltas = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [lift, 0.0, 0.0, 0.0],
        [0.0, moment, 0.0, 0.0],
        [0.0, -moment, 0.0, 0.0],
        [0.0, 0.0, moment, 0.0],
        [0.0, 0.0, -moment, 0.0],
    ])
    commands = [allocate_nominal(wrench) for wrench in np.asarray(base_wrench) + deltas]
    return np.array([*commands, normalized_command(previous_sent_command)])


def reference_model(dt):
    """Drive the existing rigid body through four rotor-mounted MuJoCo sites."""
    root = ET.fromstring(MODEL_XML)
    body = root.find("./worldbody/body[@name='pet']")
    actuators = root.find("actuator")
    actuators.clear()
    yaw_ratio = ACTUATOR["yaw_moment_to_thrust_ratio_m"]
    for name, position, sign in zip(
        ACTUATOR["order"], ACTUATOR["rotor_centers_body_m"], ACTUATOR["yaw_reaction_torque_sign"]
    ):
        site = f"reference_{name}"
        ET.SubElement(body, "site", name=site, pos=" ".join(map(str, position)), size="0.001")
        ET.SubElement(actuators, "motor", name=f"thrust_{name}", site=site,
                      gear=f"0 0 1 0 0 {sign * yaw_ratio}", ctrllimited="false")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = dt
    return model


def rotation_matrix(quaternion):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion)
    return matrix.reshape(3, 3)


def minimum_clearance(model, data, geometry_ids, floor_z):
    mujoco.mj_kinematics(model, data)
    clearances = []
    for geom in geometry_ids:
        z_in_geom = data.geom_xmat[geom, 6:9]
        size = model.geom_size[geom]
        geom_type = model.geom_type[geom]
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(z_in_geom) @ size
        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + size[1] * abs(z_in_geom[2])
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = size[0] * np.linalg.norm(z_in_geom[:2]) + size[1] * abs(z_in_geom[2])
        else:
            raise ValueError(f"Unsupported contact geometry {model.geom(geom).name}")
        clearances.append(data.geom_xpos[geom, 2] - extent - floor_z)
    return float(min(clearances))


def snapshot(scenario, *, position=(0.0, 0.0, 1.0), velocity=(0.0, 0.0, 0.0),
             body_rate=(0.0, 0.0, 0.0), tilt_rad=0.0, speed=None, rise_s=None,
             fall_s=None, delay_ticks=0):
    orientation = [np.cos(tilt_rad / 2.0), np.sin(tilt_rad / 2.0), 0.0, 0.0]
    hover_command = [float(HOVER_RPM)] * 4
    initial_speed = np.array(hover_command if speed is None else speed)
    initial_thrust = (MAX_THRUST * initial_speed ** 2).sum()
    return {
        "scenario_id": scenario,
        "release_time_s": 0.0,
        "position_world_m": list(position),
        "orientation_body_to_world_wxyz": orientation,
        "velocity_world_m_s": list(velocity),
        "angular_velocity_body_rad_s": list(body_rate),
        "specific_force_body_m_s2": [0.0, 0.0, float(initial_thrust / GEOMETRY["mass_kg"])],
        "rotor_speed_normalized": initial_speed.tolist(),
        "last_sent_motor_command": hover_command,
        "last_applied_motor_command": hover_command,
        "command_queue_oldest_first": [hover_command.copy() for _ in range(delay_ticks)],
        "actuator_parameters": {
            "rise_time_s": ACTUATOR["nominal_rise_s"] if rise_s is None else rise_s,
            "fall_time_s": ACTUATOR["nominal_fall_s"] if fall_s is None else fall_s,
            "max_thrust_per_rotor_N": MAX_THRUST.tolist(),
            "delay_ticks": delay_ticks,
        },
    }


class ReferenceRun:
    def __init__(self, initial, dt=TIMING["physics_step_s"]):
        self.model = reference_model(dt)
        self.data = mujoco.MjData(self.model)
        self.dt = dt
        self.substeps = round(CONTROL_STEP / dt)
        if not np.isclose(self.substeps * dt, CONTROL_STEP, atol=1e-12, rtol=0):
            raise ValueError("Physics step must divide the control interval")
        self.body = self.model.body(GEOMETRY["body_name"]).id
        self.geometries = np.flatnonzero(self.model.geom_bodyid == self.body)
        self.floor_z = self.model.geom(GEOMETRY["floor_name"]).pos[2]
        self.data.qpos[:3] = initial["position_world_m"]
        self.data.qpos[3:7] = initial["orientation_body_to_world_wxyz"]
        self.data.qvel[:3] = initial["velocity_world_m_s"]
        self.data.qvel[3:6] = initial["angular_velocity_body_rad_s"]
        self.release_time = self.data.time = initial["release_time_s"]
        self.specific_force = np.array(initial["specific_force_body_m_s2"])
        self.speed = np.array(initial["rotor_speed_normalized"])
        self.last_sent = np.array(initial["last_sent_motor_command"])
        self.applied = np.array(initial["last_applied_motor_command"])
        self.queue = [np.array(command) for command in initial["command_queue_oldest_first"]]
        motor = initial["actuator_parameters"]
        if len(self.queue) != motor["delay_ticks"]:
            raise ValueError("Motor command queue length does not match the configured delay")
        self.rise_s = np.broadcast_to(motor["rise_time_s"], (4,))
        self.fall_s = np.broadcast_to(motor["fall_time_s"], (4,))
        self.thrust_limit = np.array(motor["max_thrust_per_rotor_N"])
        self.last_mean_thrust = self.thrust_limit * self.speed ** 2
        mujoco.mj_forward(self.model, self.data)
        self.clearance = self.minimum = self.measure_clearance()
        self.status = "floor_contact" if self.clearance <= 0.0 else "running"

    def measure_clearance(self):
        return minimum_clearance(self.model, self.data, self.geometries, self.floor_z)

    def warning_counts(self):
        return tuple(self.data.warning[int(warning)].number for warning in BAD_WARNINGS)

    def step(self, command):
        if self.status != "running":
            raise RuntimeError("Cannot step after a terminal physical event")
        self.last_sent = normalized_command(command)
        self.queue.append(self.last_sent)
        self.applied = self.queue.pop(0)
        start_time = self.data.time
        start_velocity = self.data.qvel[:3].copy()
        for _ in range(self.substeps):
            self.speed, self.last_mean_thrust = advance_motor(
                self.speed, self.applied, self.rise_s, self.fall_s, self.thrust_limit, self.dt
            )
            self.data.ctrl[:] = self.last_mean_thrust
            expected_time = self.data.time + self.dt
            warnings = self.warning_counts()
            mujoco.mj_step(self.model, self.data)
            state_ok = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
            if not state_ok or warnings != self.warning_counts() or not np.isclose(
                self.data.time, expected_time, rtol=0, atol=1e-10
            ):
                self.status = "numerical_failure"
                return
            self.clearance = self.measure_clearance()
            self.minimum = min(self.clearance, self.minimum)
            if self.clearance <= 0.0:
                self.status = "floor_contact"
                break
        acceleration = (self.data.qvel[:3] - start_velocity) / (self.data.time - start_time)
        self.specific_force = rotation_matrix(self.data.qpos[3:7]).T @ (acceleration - GRAVITY)

    def readout(self):
        return {
            "time_s": float(self.data.time - self.release_time),
            "position_world_m": self.data.qpos[:3].tolist(),
            "orientation_body_to_world_wxyz": self.data.qpos[3:7].tolist(),
            "velocity_world_m_s": self.data.qvel[:3].tolist(),
            "angular_velocity_body_rad_s": self.data.qvel[3:6].tolist(),
            "specific_force_body_m_s2": self.specific_force.tolist(),
            "rotor_speed_normalized": self.speed.tolist(),
            "last_sent_motor_command": self.last_sent.tolist(),
            "last_applied_motor_command": self.applied.tolist(),
            "command_queue_oldest_first": [command.tolist() for command in self.queue],
            "last_substep_mean_thrust_N": self.last_mean_thrust.tolist(),
            "min_airframe_clearance_m": float(self.minimum),
            "physical_status": self.status,
        }


def is_settled(data):
    upright = rotation_matrix(data.qpos[3:7])[2, 2]
    return (
        np.linalg.norm(data.qpos[:3] - HOVER_TARGET) <= RECOVERY["max_position_error_m"]
        and np.linalg.norm(data.qvel[:3]) <= RECOVERY["max_speed_m_s"]
        and upright >= np.cos(np.deg2rad(RECOVERY["max_tilt_deg"]))
        and np.linalg.norm(data.qvel[3:6]) <= RECOVERY["max_body_rate_rad_s"]
    )


class RecoveryClock:
    """Evaluate the hold interval on integer control boundaries after release."""

    def __init__(self):
        self.stable_from = None

    def boundary(self, tick, settled, physical_status="running"):
        if physical_status != "running":
            return physical_status
        if not settled:
            self.stable_from = None
        elif self.stable_from is None:
            self.stable_from = tick
        if self.stable_from is not None and tick - self.stable_from >= round(
            RECOVERY["stable_window_s"] / CONTROL_STEP
        ):
            return "recovered"
        return "timeout" if tick >= round(RECOVERY["horizon_s"] / CONTROL_STEP) else "running"


def verify_frames_and_allocation():
    run = ReferenceRun(snapshot("tilted_wrench", tilt_rad=0.6))
    model, data = run.model, run.data
    inertial_rotation = rotation_matrix(model.body_iquat[run.body])
    inertia = inertial_rotation @ np.diag(model.body_inertia[run.body]) @ inertial_rotation.T
    np.testing.assert_allclose(inertia, np.diag(GEOMETRY["inertia_body_diagonal_kg_m2"]), atol=1e-12)
    np.testing.assert_allclose(model.body_ipos[run.body], GEOMETRY["center_of_mass_body_m"], atol=1e-12)
    np.testing.assert_allclose(model.body_mass[run.body], GEOMETRY["mass_kg"], atol=1e-12)
    np.testing.assert_allclose(np.array([model.site(f"reference_{n}").pos for n in ACTUATOR["order"]]),
                               ACTUATOR["rotor_centers_body_m"], atol=1e-12)

    body_to_world = rotation_matrix(data.qpos[3:7])
    basis = np.eye(4)
    for forces in [*basis, np.array([2.0, 4.0, 1.0, 3.0])]:
        data.ctrl[:] = forces
        mujoco.mj_forward(model, data)
        thrust, *torque = MIXER @ forces
        generalized = np.concatenate((body_to_world[:, 2] * thrust, torque))
        np.testing.assert_allclose(data.qfrc_actuator, generalized, atol=ACCEPTANCE["rotor_step"]["mixing_atol"])

    external_force = np.array([0.3, -0.5, 0.2])
    external_moment = np.array([0.03, -0.02, 0.01])
    data.xfrc_applied[run.body] = np.concatenate((external_force, external_moment))
    mujoco.mj_forward(model, data)
    thrust, *torque = MIXER @ data.ctrl
    linear_acceleration = GRAVITY + (body_to_world[:, 2] * thrust + external_force) / model.body_mass[run.body]
    angular_acceleration = np.linalg.solve(inertia, torque + body_to_world.T @ external_moment)
    np.testing.assert_allclose(data.qacc, np.r_[linear_acceleration, angular_acceleration], atol=1e-9)

    qpos = data.qpos.copy()
    initial_rotation = qpos[3:7].copy()
    local_delta = np.array([np.cos(0.005), 0.0, np.sin(0.005), 0.0])
    expected_q = np.empty(4)
    mujoco.mju_mulQuat(expected_q, initial_rotation, local_delta)
    mujoco.mj_integratePos(model, qpos, np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), CONTROL_STEP)
    np.testing.assert_allclose(qpos[:3] - data.qpos[:3], [CONTROL_STEP, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(qpos[3:7], expected_q, atol=1e-12)

    desired = MIXER @ np.array([2.0, 4.0, 1.0, 3.0])
    np.testing.assert_allclose(MIXER @ (MAX_THRUST * allocate_nominal(desired) ** 2), desired, atol=1e-10)
    np.testing.assert_allclose(allocate_nominal([25.0, 0.0, 0.0, 0.0]), np.ones(4), atol=1e-10)
    candidate_input = [float(-GEOMETRY["mass_kg"] * GRAVITY[2]), 0.0, 0.0, 0.0]
    previous_command = [0.4, 0.5, 0.6, 0.7]
    candidates = candidate_commands(candidate_input, previous_command)
    np.testing.assert_allclose(candidates[0], HOVER_RPM, atol=1e-10)
    np.testing.assert_allclose(candidates[-1], previous_command, atol=1e-10)
    return {"inertia_body_kg_m2": inertia.tolist(), "wrench_per_unit_thrust": MIXER.tolist(),
            "candidate_hover_wrench": candidate_input, "previous_sent_command": previous_command,
            "candidate_motor_commands": dict(zip(SPEC["action_interface"]["candidate_order"], candidates.tolist()))}


def verify_hover_and_clock():
    initial = snapshot("nominal_hover")
    run = ReferenceRun(initial)
    clock = RecoveryClock()
    clock.boundary(0, is_settled(run.data))
    limits = ACCEPTANCE["hover"]
    maximum_position_error = maximum_speed = maximum_tilt = maximum_rate = 0.0
    confirmed_tick = None
    for tick in range(1, round(limits["duration_s"] / CONTROL_STEP) + 1):
        run.step(initial["last_sent_motor_command"])
        maximum_position_error = max(maximum_position_error, np.linalg.norm(run.data.qpos[:3] - HOVER_TARGET))
        maximum_speed = max(maximum_speed, np.linalg.norm(run.data.qvel[:3]))
        upright = rotation_matrix(run.data.qpos[3:7])[2, 2]
        maximum_tilt = max(maximum_tilt, np.rad2deg(np.arccos(np.clip(upright, -1.0, 1.0))))
        maximum_rate = max(maximum_rate, np.linalg.norm(run.data.qvel[3:6]))
        if confirmed_tick is None and clock.boundary(tick, is_settled(run.data), run.status) == "recovered":
            confirmed_tick = tick
    assert run.status == "running"
    assert maximum_position_error <= limits["max_position_error_m"]
    assert maximum_speed <= limits["max_speed_m_s"]
    assert maximum_tilt <= limits["max_tilt_deg"]
    assert maximum_rate <= limits["max_body_rate_rad_s"]
    assert confirmed_tick == 50
    np.testing.assert_allclose(run.specific_force, -GRAVITY, atol=1e-9)

    interrupted = RecoveryClock()
    for tick in range(76):
        assert interrupted.boundary(tick, tick != 25) == "running"
    assert interrupted.boundary(76, True) == "recovered"
    deadline = RecoveryClock()
    deadline.boundary(750, True)
    assert deadline.boundary(800, True, "floor_contact") == "floor_contact"
    assert deadline.boundary(800, True) == "recovered"
    assert RecoveryClock().boundary(800, False) == "timeout"
    return {"initial": initial, "duration_s": limits["duration_s"], "confirmed_at_s": confirmed_tick * CONTROL_STEP,
            "max_position_error_m": float(maximum_position_error), "max_speed_m_s": float(maximum_speed),
            "max_tilt_deg": float(maximum_tilt), "max_body_rate_rad_s": float(maximum_rate),
            "final": run.readout()}


def verify_motor_steps():
    samples = {}
    start_and_target = [("rise", 0.2, 0.8, 0.05), ("fall", 0.8, 0.2, 0.05),
                        ("asymmetric_rise", 0.2, 0.8, 0.07), ("asymmetric_fall", 0.8, 0.2, 0.03)]
    for name, start, goal, tau in start_and_target:
        rise_s, fall_s = (0.07, 0.03) if name.startswith("asymmetric") else (0.05, 0.05)
        initial = snapshot(name, speed=[start, HOVER_RPM, HOVER_RPM, HOVER_RPM], rise_s=rise_s, fall_s=fall_s)
        command = [goal, HOVER_RPM, HOVER_RPM, HOVER_RPM]
        run = ReferenceRun(initial)
        readings = []
        for tick in range(1, 11):
            run.step(command)
            elapsed = tick * CONTROL_STEP
            expected = goal + (start - goal) * np.exp(-elapsed / tau)
            np.testing.assert_allclose(run.speed, [expected, HOVER_RPM, HOVER_RPM, HOVER_RPM],
                                       atol=ACCEPTANCE["rotor_step"]["normalized_speed_atol"], rtol=0)
            if tick in (1, 5, 10):
                t = np.linspace(elapsed - run.dt, elapsed, 10001)
                instantaneous_force = MAX_THRUST[0] * (goal + (start - goal) * np.exp(-t / tau)) ** 2
                quadrature = np.sum(instantaneous_force[:-1] + instantaneous_force[1:]) / (2 * (len(t) - 1))
                np.testing.assert_allclose(run.last_mean_thrust[0], quadrature, rtol=0, atol=1e-8)
                readings.append({"time_s": elapsed, "front_speed_normalized": float(run.speed[0]),
                                 "front_endpoint_thrust_N": float(MAX_THRUST[0] * run.speed[0] ** 2),
                                 "front_last_substep_mean_thrust_N": float(run.last_mean_thrust[0])})
        samples[name] = {"initial": initial, "constant_command": command, "readings": readings}

    delayed_initial = snapshot("one_tick_delay", position=(0.0, 0.0, 0.75), velocity=(0.1, 0.0, -0.2),
                               tilt_rad=0.25, rise_s=0.0, fall_s=0.0, delay_ticks=1)
    delayed = ReferenceRun(delayed_initial)
    command = [0.4, 0.5, 0.6, 0.7]
    delayed.step(command)
    np.testing.assert_allclose(delayed.speed, HOVER_RPM, atol=1e-12)
    first_tick = delayed.readout()
    release = delayed_initial.copy()
    release.update({key: first_tick[key] for key in release if key in first_tick})
    release["scenario_id"] = "one_tick_delay_midflight_release"
    release["release_time_s"] = float(delayed.data.time)
    state_kind = mujoco.mjtState.mjSTATE_INTEGRATION
    integration_state = np.empty(mujoco.mj_stateSize(delayed.model, state_kind))
    mujoco.mj_getState(delayed.model, delayed.data, integration_state, state_kind)
    branch = ReferenceRun(release)
    mujoco.mj_setState(branch.model, branch.data, integration_state, state_kind)
    mujoco.mj_forward(branch.model, branch.data)
    delayed.step([0.8] * 4)
    branch.step([0.8] * 4)
    np.testing.assert_allclose(delayed.speed, command, atol=1e-12)
    np.testing.assert_allclose(branch.speed, delayed.speed, atol=1e-12, rtol=0)
    np.testing.assert_allclose(branch.data.qpos, delayed.data.qpos, atol=1e-12, rtol=0)
    np.testing.assert_allclose(branch.data.qvel, delayed.data.qvel, atol=1e-12, rtol=0)
    second_tick = delayed.readout()
    try:
        delayed.step([0.1, np.nan, 0.1, 0.1])
    except ValueError:
        assert delayed.readout() == second_tick
    else:
        raise AssertionError("Nonfinite command must be rejected before changing state")
    immediate = ReferenceRun(snapshot("zero_lag_zero_delay", rise_s=0.0, fall_s=0.0))
    immediate.step([-1.0, 0.3, 0.6, 1.2])
    np.testing.assert_allclose(immediate.speed, [0.0, 0.3, 0.6, 1.0], atol=1e-12)
    return {"steps": samples, "delay": {"initial": delayed_initial, "sent_commands": [command, [0.8] * 4],
                                         "first_tick": first_tick, "second_tick": second_tick,
                                         "branch_release": release, "branch_mjstate_integration": integration_state.tolist(),
                                         "branch_first_tick": branch.readout()},
            "zero_lag_clipped_command": immediate.readout()}


def verify_contact():
    upright = snapshot("upright_clearance", position=(0.0, 0.0, 0.041))
    tilted = snapshot("rotor_hits_with_positive_center", position=(0.0, 0.0, 0.20), tilt_rad=np.pi / 4.0)
    upright_run, tilted_run = ReferenceRun(upright), ReferenceRun(tilted)
    np.testing.assert_allclose(upright_run.clearance, 0.001, atol=ACCEPTANCE["contact"]["clearance_atol_m"])
    np.testing.assert_allclose(tilted_run.clearance, 0.20 - 0.44 / np.sqrt(2.0),
                               atol=ACCEPTANCE["contact"]["clearance_atol_m"])
    assert upright_run.status == "running" and tilted_run.status == "floor_contact"

    drop = snapshot("fall_through_floor_between_control_boundaries", position=(0.0, 0.0, 0.10),
                    velocity=(0.0, 0.0, -0.5), speed=[0.0] * 4)
    g = -GRAVITY[2]
    analytic_time = (-0.5 + np.sqrt(0.5 ** 2 + 2.0 * g * 0.06)) / g
    impacts = []
    for dt in (TIMING["physics_step_s"], *TIMING["refinement_steps_s"]):
        falling = ReferenceRun(drop, dt)
        for _ in range(12):
            if falling.status != "running":
                break
            falling.step([0.0] * 4)
        assert falling.status == "floor_contact"
        assert abs(falling.data.time - analytic_time) <= ACCEPTANCE["contact"]["drop_event_time_difference_s"]
        assert falling.data.qpos[2] > 0.0
        impacts.append({"physics_step_s": dt, "impact": falling.readout()})
    impact_times = [item["impact"]["time_s"] for item in impacts]
    assert max(impact_times) - min(impact_times) <= ACCEPTANCE["contact"]["drop_event_time_difference_s"]
    return {"poses": [{"initial": upright, "clearance_m": upright_run.clearance},
                      {"initial": tilted, "clearance_m": tilted_run.clearance}],
            "drop": {"initial": drop, "sent_command": [0.0] * 4,
                     "analytic_contact_s": float(analytic_time), "impacts": impacts}}


def verify_convergence_and_replay():
    initial = snapshot("tilted_descent_with_roll_reversal", position=(0.0, 0.0, 0.75),
                       velocity=(0.05, -0.12, -0.80), body_rate=(0.15, 0.0, 0.0), tilt_rad=np.deg2rad(20.0))
    schedule = [(6, [0.72, 0.90, 0.88, 0.88]), (6, [0.92, 0.75, 0.88, 0.88]), (18, [0.86] * 4)]

    def run_schedule(dt):
        run = ReferenceRun(initial, dt)
        for ticks, command in schedule:
            for _ in range(ticks):
                run.step(command)
        assert run.status == "running"
        return run.readout()

    baseline = run_schedule(TIMING["physics_step_s"])
    replay = run_schedule(TIMING["physics_step_s"])
    for key in ("position_world_m", "orientation_body_to_world_wxyz", "velocity_world_m_s",
                "angular_velocity_body_rad_s", "rotor_speed_normalized", "min_airframe_clearance_m"):
        np.testing.assert_allclose(replay[key], baseline[key], atol=ACCEPTANCE["replay"]["same_snapshot_atol"], rtol=0)
    comparison = []
    for dt in TIMING["refinement_steps_s"]:
        finer = run_schedule(dt)
        position = np.linalg.norm(np.array(baseline["position_world_m"]) - finer["position_world_m"])
        speed = np.linalg.norm(np.array(baseline["velocity_world_m_s"]) - finer["velocity_world_m_s"])
        q0 = baseline["orientation_body_to_world_wxyz"]
        q1 = finer["orientation_body_to_world_wxyz"]
        angle = 2.0 * np.rad2deg(np.arccos(np.clip(abs(np.dot(q0, q1)), 0.0, 1.0)))
        clearance = abs(baseline["min_airframe_clearance_m"] - finer["min_airframe_clearance_m"])
        limits = ACCEPTANCE["convergence"]
        assert position <= limits["max_terminal_position_difference_m"]
        assert speed <= limits["max_terminal_velocity_difference_m_s"]
        assert angle <= limits["max_terminal_attitude_difference_deg"]
        assert clearance <= limits["max_min_clearance_difference_m"]
        comparison.append({"physics_step_s": dt, "terminal_position_difference_m": float(position),
                           "terminal_velocity_difference_m_s": float(speed),
                           "terminal_attitude_difference_deg": float(angle),
                           "min_clearance_difference_m": float(clearance), "final": finer})
    return {"initial": initial, "schedule_ticks_and_commands": schedule, "baseline": baseline,
            "refinements": comparison, "same_snapshot_replay_passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-fixture", type=Path, help="Write the checked input and output fixture as JSON")
    args = parser.parse_args()
    results = {"spec_schema_version": SPEC["schema_version"], "mujoco_version": mujoco.__version__,
               "numpy_version": np.__version__,
               "frames_and_allocation": verify_frames_and_allocation(), "hover_and_clock": verify_hover_and_clock(),
               "rotor_steps": verify_motor_steps(), "contact": verify_contact(),
               "convergence_and_replay": verify_convergence_and_replay()}
    if args.write_fixture is not None:
        args.write_fixture.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name in ("frames_and_allocation", "hover_and_clock", "rotor_steps", "contact", "convergence_and_replay"):
        print(f"PASS {name}")


if __name__ == "__main__":
    main()
