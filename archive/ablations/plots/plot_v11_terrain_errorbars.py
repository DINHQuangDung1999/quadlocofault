"""Plot the v11 rough-terrain success table as mean ± sample-SD dot plots."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "logs/evaluation/v11_all_joint_terrain_strata_seeds0to4"
INPUT = RESULTS / "rough_locomotion_lifetime.csv"
OUTPUT = RESULTS / "figures"
TERRAINS = (
    ("rough", "Rough"), ("grid", "Grid"),
    ("slope_up", "Slope up"), ("slope_down", "Slope down"),
    ("stairs_up", "Stairs up"), ("stairs_down", "Stairs down"),
)
MODELS = (
    ("EquivGCN", "EGAL", "#0072B2", "o", -0.22),
    ("FLEX", "DreamFLEX", "#D55E00", "s", 0.0),
    ("FTNet", "FT-Net", "#009E73", "D", 0.22),
)


def main() -> None:
    counts = defaultdict(lambda: [0, 0, set()])
    with INPUT.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["fault_coefficient"], row["terrain"], row["model"], int(row["seed"]))
            record = counts[key]
            record[0] += int(row["num_distance_successes"])
            record[1] += int(row["num_envs"])
            record[2].add(row["fault_joint"])
    if len(counts) != 2 * len(TERRAINS) * len(MODELS) * 5:
        raise ValueError("Expected complete results for three models, six terrains, two fault strengths and five seeds")
    if any(len(joints) != 12 or total != 3600 for _, total, joints in counts.values()):
        raise ValueError("Expected 12 joints and 300 environments per joint in every seed")

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.1), sharex=True, sharey=True)
    y = np.arange(len(TERRAINS))
    for ax, (alpha, title) in zip(axes, (("0.0", "Complete failure ($\\alpha=0.0$)"), ("0.1", "Severe partial failure ($\\alpha=0.1$)"))):
        for model, label, color, marker, offset in MODELS:
            seed_rates = [
                [100 * counts[(alpha, terrain, model, seed)][0] / counts[(alpha, terrain, model, seed)][1]
                 for seed in range(5)]
                for terrain, _ in TERRAINS
            ]
            means = [statistics.mean(values) for values in seed_rates]
            sds = [statistics.stdev(values) for values in seed_rates]
            ax.errorbar(means, y + offset, xerr=sds, fmt=marker, linestyle="none",
                        color=color, label=label, markersize=5.5, capsize=3,
                        elinewidth=1.35, capthick=1.1)
        ax.set_title(title)
        ax.set_xlim(-2, 102)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yticks(y, [label for _, label in TERRAINS])
        ax.invert_yaxis()
        ax.grid(axis="x", color="0.86")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Distance success rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    fig.text(0.5, 0.01, "Points: mean across five seeds; whiskers: sample SD. Each seed pools 300 trials for each of 12 faulty joints.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.91), w_pad=2.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension, kwargs in (("pdf", {}), ("png", {"dpi": 250})):
        path = OUTPUT / f"v11_terrain_success_errorbars.{extension}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
