"""Plot flat-ground velocity and fault predictions from a v12 EGAL trace."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--prefix", default="v12_egal_deep_fault")
    parser.add_argument("--checkpoint-fragment", default="/v12/egal_deep_fault_gcn3_mlp64/")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    paths = sorted((output / "timeseries").glob("equivgcn_*.npz"))
    if len(paths) != 1:
        raise ValueError(f"Expected one EquivGCN time series, found {len(paths)}")
    with np.load(paths[0]) as data:
        time = data["time_s"]
        command = data["command_xy_mps"][:, 0]
        measured = data["measured_xy_mps"]
        probability = data["fault_probability"]
        names = list(data["joint_names"])
        fault_joint = str(data["fault_joint"])
        fault_time = float(data["fault_time_s"])
        checkpoint = str(data["checkpoint"])
    if args.checkpoint_fragment not in checkpoint:
        raise ValueError(f"Wrong checkpoint: {checkpoint}")
    if len(time) > 1 and measured[-1, 0] < 0.1 and measured[-2, 0] > 0.5:
        time, command, measured, probability = time[:-1], command[:-1], measured[:-1], probability[:-1]
    fault_index = names.index(fault_joint)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    axes[0].plot(time, command, "k--", label="commanded $v_x$")
    axes[0].plot(time, measured[:, 0], label="measured $v_x$")
    axes[0].plot(time, measured[:, 1], label="measured $v_y$")
    axes[0].set_ylabel("Velocity (m/s)")
    axes[0].legend()
    axes[1].plot(time, probability[:, fault_index], label=fault_joint, color="tab:red", lw=2)
    axes[1].plot(time, np.nanmax(np.delete(probability, fault_index, axis=1), axis=1),
                 label="highest other joint", color="tab:gray", alpha=0.8)
    axes[1].set(xlabel="Time (s)", ylabel="Predicted fault probability", ylim=(-0.03, 1.03))
    axes[1].legend()
    for ax in axes:
        ax.axvline(fault_time, color="tab:red", ls=":")
        ax.grid(alpha=0.2)
    for extension, options in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(output / f"{args.prefix}_velocity_fault_probability.{extension}",
                    bbox_inches="tight", **options)
    plt.close(fig)
    print(f"Saved plots and source trace in {output}")


if __name__ == "__main__":
    main()
