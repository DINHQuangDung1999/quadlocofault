"""Plot matched deep-fault EGAL traces and side-pooled diagnostics."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def save(fig, output: Path, name: str) -> None:
    for extension, options in (("pdf", {}), ("png", {"dpi": 300})):
        path = output / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep-trace", type=Path, required=True)
    parser.add_argument("--side-pooled-trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    deep = load(args.deep_trace)
    side = load(args.side_pooled_trace)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    for key in ("fault_joint", "fault_coefficient", "fault_time_s", "joint_names"):
        if not np.array_equal(deep[key], side[key]):
            raise ValueError(f"Traces disagree on {key}")
    if not np.array_equal(deep["actual_joint_names"], side["actual_joint_names"]):
        raise ValueError("Joint order differs between models")
    fault_time = float(side["fault_time_s"])
    coefficient = float(side["fault_coefficient"])
    stem = f"v12_deep_fault_side_pooled_alpha_{coefficient:.1f}"

    fig, axes = plt.subplots(3, 4, figsize=(12.6, 7.5), sharex=True, layout="constrained")
    for joint_index, ax in enumerate(axes.flat):
        for trace, label, color in (
            (deep, "Deep fault EGAL", "tab:blue"),
            (side, "Deep fault + side pooled EGAL", "tab:orange"),
        ):
            alive = trace["alive"].astype(bool)
            ax.plot(trace["time_s"][alive], trace["joint_position_rad"][alive, 0, joint_index],
                    color=color, lw=1.1, label=label)
        ax.axvline(fault_time, color="0.4", ls=":", lw=1)
        ax.set_title(str(side["actual_joint_names"][joint_index]), fontsize=9)
        ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=9)
    fig.supxlabel("Time (s)")
    fig.supylabel("Measured joint position (rad)")
    save(fig, output, stem + "_12_joint_positions")

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.0), sharex=True, layout="constrained")
    for trace, label, color in (
        (deep, "Deep fault EGAL", "tab:blue"),
        (side, "Deep fault + side pooled EGAL", "tab:orange"),
    ):
        valid = trace["alive"].astype(bool)
        t = trace["time_s"][valid]
        axes[0].plot(t, trace["measured_xy_mps"][valid, 0], color=color, label=label)
        axes[1].plot(t, trace["base_height_m"][valid], color=color, label=label)
        joint_index = list(trace["joint_names"]).index(str(trace["fault_joint"]))
        axes[2].plot(t, trace["fault_probability"][valid, joint_index], color=color, label=label)
    axes[0].plot(deep["time_s"], deep["command_xy_mps"][:, 0], "k--", label="commanded $v_x$")
    axes[0].set_ylabel("Forward velocity (m/s)")
    axes[1].set_ylabel("Base height (m)")
    axes[2].set(xlabel="Time (s)", ylabel="FL calf fault probability", ylim=(-0.03, 1.03))
    for ax in axes:
        ax.axvline(fault_time, color="0.4", ls=":", lw=1)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    save(fig, output, stem + "_velocity_height_probability_comparison")

    time = side["time_s"]
    alive = side["alive"].astype(bool)
    fault_joint = str(side["fault_joint"])
    fault_index = list(side["joint_names"]).index(fault_joint)
    probability = side["fault_probability"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 6.8), sharex=True, layout="constrained")
    axes[0].plot(time[alive], side["command_xy_mps"][alive, 0], "k--", label="commanded $v_x$")
    axes[0].plot(time[alive], side["measured_xy_mps"][alive, 0], color="tab:orange", label="measured $v_x$")
    axes[0].plot(time[alive], side["measured_xy_mps"][alive, 1], color="tab:blue", alpha=0.7, label="measured $v_y$")
    axes[0].set_ylabel("Velocity (m/s)")
    axes[1].plot(time[alive], side["base_height_m"][alive], color="tab:orange")
    axes[1].set_ylabel("Base height (m)")
    axes[2].plot(time[alive], probability[alive, fault_index], color="tab:red", label=fault_joint)
    axes[2].plot(time[alive], np.max(np.delete(probability[alive], fault_index, axis=1), axis=1),
                 color="0.5", label="highest other joint")
    axes[2].set(xlabel="Time (s)", ylabel="Fault probability", ylim=(-0.03, 1.03))
    for ax in axes:
        ax.axvline(fault_time, color="0.4", ls=":", lw=1)
        ax.grid(alpha=0.2)
        if ax is not axes[1]:
            ax.legend(fontsize=8)
    save(fig, output, stem + "_velocity_height_probability")


if __name__ == "__main__":
    main()
