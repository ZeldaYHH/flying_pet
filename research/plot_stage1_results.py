"""Generate the four-panel stage-one reference figure from the checked fixture."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

from research.stage1_reference import CONTROL_STEP, GRAVITY, ReferenceRun, rotation_matrix


def replay_positions(initial, schedule, expected):
    run = ReferenceRun(initial)
    positions = [run.data.qpos[:3].copy()]
    for ticks, command in schedule:
        for _ in range(ticks):
            run.step(command)
            positions.append(run.data.qpos[:3].copy())
    np.testing.assert_allclose(positions[-1], expected["position_world_m"], rtol=0, atol=1e-10)
    assert run.status == expected["physical_status"]
    return np.array(positions)


def plot_motor(ax, rise):
    initial = rise["initial"]
    start = initial["rotor_speed_normalized"][0]
    target = rise["constant_command"][0]
    limit = initial["actuator_parameters"]["max_thrust_per_rotor_N"][0]
    tau = initial["actuator_parameters"]["rise_time_s"]
    time = np.linspace(0, rise["readings"][-1]["time_s"], 300)
    predicted_force = limit * (target + (start - target) * np.exp(-time / tau)) ** 2
    ax.axhline(limit * target**2, color="#627383", ls="--", lw=1.3)
    ax.text(2, limit * target**2 + 0.12, f"稳态目标  {limit * target**2:.2f} N", color="#48596A")
    ax.plot(1000 * time, predicted_force, color="#107F79", lw=2, label="一阶电机模型")
    for i, point in enumerate(rise["readings"]):
        force = point["front_endpoint_thrust_N"]
        t_ms = 1000 * point["time_s"]
        ax.scatter(t_ms, force, s=33, facecolor="#FFFFFF", edgecolor="#107F79", lw=1.6, zorder=3,
                   label="仿真采样" if i == 0 else None)
        ax.annotate(f"{force:.2f} N", (t_ms, force), xytext=(6, -13), textcoords="offset points")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set(xlabel="指令发出后时间（ms）", ylabel="前旋翼推力（N）", xlim=(0, 114), ylim=(0, 3.65))
    ax.set_title(f"单电机加速  ·  时间常数 {1000 * tau:g} ms", loc="left")


def plot_descent(ax, descent):
    end = descent["baseline"]
    position = replay_positions(descent["initial"], descent["schedule_ticks_and_commands"], end)
    horizontal = -position[:, 1]
    height = position[:, 2]
    ax.plot(horizontal, height, color="#2B64AC", lw=2.2)
    for step in (0, 10, 20, len(position) - 1):
        ax.scatter(horizontal[step], height[step], color="#2B64AC", s=30, zorder=3)
        offset = (-6, 8) if step == len(position) - 1 else (7, 5)
        ax.annotate(f"{1000 * CONTROL_STEP * step:.0f} ms", (horizontal[step], height[step]),
                    xytext=offset, textcoords="offset points", ha="right" if offset[0] < 0 else "left")
    ax.set(xlabel="横向位移（沿世界系 −y，m）", ylabel="机体中心高度（m）", xlim=(-0.008, 0.205),
           ylim=(0.55, 0.775), xticks=[0, 0.05, 0.10, 0.15, 0.20])
    upright = rotation_matrix(np.array(end["orientation_body_to_world_wxyz"]))[2, 2]
    tilt = np.rad2deg(np.arccos(np.clip(upright, -1, 1)))
    ax.text(0.98, 0.92, f"末端倾角 {tilt:.2f}°，仍向下 {abs(end['velocity_world_m_s'][2]):.2f} m/s",
            ha="right", va="top", transform=ax.transAxes, color="#48596A", fontsize=9.5)
    ax.set_title("倾斜下坠  ·  预设电机指令", loc="left")


def plot_hover(ax, hover):
    initial = hover["initial"]
    ticks = round(hover["duration_s"] / CONTROL_STEP)
    position = replay_positions(initial, [(ticks, initial["last_sent_motor_command"])], hover["final"])
    ax.plot(CONTROL_STEP * np.arange(ticks + 1), position[:, 2], color="#107F79", lw=2.2)
    ax.text(0.98, 0.08, f"最大位置偏移 {hover['max_position_error_m']:g} m", transform=ax.transAxes,
            ha="right", color="#48596A")
    ax.set(xlabel="时间（s）", ylabel="机体中心高度（m）", xlim=(0, hover["duration_s"]),
           ylim=(0.98, 1.02), yticks=[0.98, 0.99, 1.00, 1.01, 1.02], xticks=np.linspace(0, hover["duration_s"], 5))
    ax.set_title("悬停  ·  从理想平衡状态出发", loc="left")


def plot_contact(ax, drop):
    exact_time = drop["analytic_contact_s"]
    initial = ReferenceRun(drop["initial"])
    time = np.linspace(0, exact_time, 200)
    clearance = initial.clearance + initial.data.qvel[2] * time + 0.5 * GRAVITY[2] * time**2
    ax.axhline(0, lw=1.1, color="#7D8793")
    ax.plot(1000 * time, 1000 * clearance, color="#2B64AC", lw=2, label="解析落体")
    impacts = [record["impact"] for record in drop["impacts"]]
    times = np.array([impact["time_s"] for impact in impacts]) * 1000
    ax.scatter(times, [1000 * impact["min_airframe_clearance_m"] for impact in impacts],
               s=35, color="#B75127", zorder=3, label="仿真首触地")
    ax.text(0.03, 0.16, f"解析 {1000 * exact_time:.2f} ms    仿真 {times.min():.0f}–{times.max():.0f} ms",
            transform=ax.transAxes, color="#48596A")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.set(xlabel="释放后时间（ms）", ylabel="机体最低点离地间隙（mm）", xlim=(0, 76), ylim=(-7, 69))
    ax.set_title("触地检测  ·  电机关闭", loc="left")


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=directory / "stage1_results.png")
    args = parser.parse_args()
    fixture = json.loads((directory / "stage1_fixture.json").read_text(encoding="utf-8"))
    descent = fixture["convergence_and_replay"]
    refinement = min(descent["refinements"], key=lambda item: item["physics_step_s"])

    font_candidates = ["Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei"]
    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": [name for name in font_candidates if name in installed_fonts] + ["DejaVu Sans"],
        "font.size": 10,
        "text.color": "#152A3B",
        "axes.labelcolor": "#364A5B",
        "axes.edgecolor": "#C4CCD4",
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": "#475C6B",
        "ytick.color": "#475C6B",
        "grid.color": "#E3E9EE",
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    fig.subplots_adjust(left=0.094, right=0.97, top=0.82, bottom=0.15, wspace=0.32, hspace=0.65)
    plot_motor(axes[0, 0], fixture["rotor_steps"]["steps"]["rise"])
    plot_descent(axes[0, 1], descent)
    plot_hover(axes[1, 0], fixture["hover_and_clock"])
    plot_contact(axes[1, 1], fixture["contact"]["drop"])
    for ax in axes.flat:
        ax.grid(axis="y", lw=0.7)
        ax.tick_params(length=0, pad=5)
    fig.text(0.094, 0.93, "飞行器第一阶段参考仿真", fontsize=22, weight="bold")
    fig.text(0.094, 0.881, "四旋翼动力学验收  ·  控制周期 10 ms  ·  基准物理步长 2 ms", color="#48596A", fontsize=11)
    fig.text(0.094, 0.046,
             f"同一下坠算例以 0.5 ms 步长重跑，末端位置相差 {1000 * refinement['terminal_position_difference_m']:.2f} mm，"
             f"姿态相差 {refinement['terminal_attitude_difference_deg']:.4f}°。",
             color="#48596A", fontsize=9.5)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
