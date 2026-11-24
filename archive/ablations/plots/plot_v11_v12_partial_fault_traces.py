"""Compare v11 EGAL and v12 deep-fault flat recovery at two partial strengths."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {"v11_baseline": ("v11 EGAL", "tab:blue"), "v12_deep": ("v12 deep fault", "tab:orange")}


def load_trace(output: Path, model: str, coefficient: str) -> dict:
    path = output / model / "timeseries" / f"equivgcn_FL_calf_joint_seed_0_fault_{coefficient}.npz"
    with np.load(path) as data:
        trace = {key: data[key].copy() for key in data.files}
    if "base_height_m" not in trace or "joint_position_rad" not in trace:
        raise ValueError(f"Missing base height or joint position in {path}")
    trace["path"] = path
    return trace


def save_figure(fig, output: Path, stem: str) -> None:
    for extension, options in (("pdf", {}), ("png", {"dpi": 250})):
        fig.savefig(output / f"{stem}.{extension}", bbox_inches="tight", **options)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--coefficients", nargs="+", default=["0.1", "0.3"])
    args = parser.parse_args()
    output = args.output_dir.resolve()
    summary = []
    for coefficient in args.coefficients:
        traces = {model: load_trace(output, model, coefficient) for model in MODELS}
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
        for model, (label, color) in MODELS.items():
            d = traces[model]
            time = d["time_s"]
            alive = d["alive"].astype(bool)
            index = list(d["joint_names"]).index("FL_calf_joint")
            probability = d["fault_probability"][:, index]
            axes[0].plot(time[alive], d["measured_xy_mps"][alive, 0], label=label, color=color)
            axes[1].plot(time[alive], d["base_height_m"][alive], label=label, color=color)
            axes[2].plot(time[alive], probability[alive], label=label, color=color)
            post = alive & (time >= 4.0) & (time < 9.9)
            if not post.any():
                raise ValueError(f"No steady post-fault samples in {d['path']}")
            summary.append({
                "model": model, "fault_coefficient": coefficient,
                "samples": int(post.sum()),
                "mean_abs_vx_error_mps": float(np.mean(np.abs(d["measured_xy_mps"][post, 0] - d["command_xy_mps"][post, 0]))),
                "mean_base_height_m": float(np.mean(d["base_height_m"][post])),
                "std_base_height_m": float(np.std(d["base_height_m"][post], ddof=1)),
                "mean_true_fault_probability": float(np.mean(probability[post])),
                "fraction_true_fault_probability_below_0_5": float(np.mean(probability[post] < 0.5)),
            })
        first = traces["v11_baseline"]
        axes[0].plot(first["time_s"], first["command_xy_mps"][:, 0], "k--", label="commanded $v_x$")
        for ax in axes:
            ax.axvline(3.0, color="0.4", linestyle=":")
            ax.grid(alpha=0.2)
            ax.legend(loc="best")
        axes[0].set_ylabel("Forward velocity (m/s)")
        axes[1].set_ylabel("Base height (m)")
        axes[2].set(xlabel="Time (s)", ylabel="FL calf fault probability", ylim=(-0.03, 1.03))
        save_figure(fig, output, f"v11_v12_velocity_height_faultprob_alpha_{coefficient}")

        fig, axes = plt.subplots(3, 4, figsize=(13, 8), sharex=True, layout="constrained")
        joint_names = list(first["actual_joint_names"])
        for joint_index, ax in enumerate(axes.flat):
            for model, (label, color) in MODELS.items():
                d = traces[model]
                if list(d["actual_joint_names"]) != joint_names:
                    raise ValueError("Joint order differs between models")
                time = d["time_s"]
                alive = d["alive"].astype(bool)
                ax.plot(time[alive], d["joint_position_rad"][alive, 0, joint_index],
                        color=color, lw=1, label=label)
            ax.axvline(3.0, color="0.4", linestyle=":")
            ax.set_title(joint_names[joint_index], fontsize=9)
            ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=8)
        fig.supxlabel("Time (s)")
        fig.supylabel("Joint position (rad)")
        save_figure(fig, output, f"v11_v12_joint_positions_alpha_{coefficient}")
    with (output / "postfault_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote comparison plots and {output / 'postfault_summary.csv'}")


if __name__ == "__main__":
    main()
