"""Overall v11 distance success, pooled over terrain and faulty-joint strata."""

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
MODELS = (
    ("EquivGCN", "EGAL", "#0072B2"),
    ("FLEX", "DreamFLEX", "#D55E00"),
    ("FTNet", "FT-Net", "#009E73"),
)
ALPHAS = (("0.0", "Complete failure\n$\\alpha=0.0$"),
          ("0.1", "Severe partial failure\n$\\alpha=0.1$"))


def main() -> None:
    pooled = defaultdict(lambda: [0, 0, set()])
    with INPUT.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["fault_coefficient"], row["model"], int(row["seed"]))
            item = pooled[key]
            item[0] += int(row["num_distance_successes"])
            item[1] += int(row["num_envs"])
            item[2].add((row["terrain"], row["fault_joint"]))

    if len(pooled) != len(ALPHAS) * len(MODELS) * 5:
        raise ValueError("Expected all five seeds for three models at two fault strengths")
    if any(total != 21600 or len(strata) != 72 for _, total, strata in pooled.values()):
        raise ValueError("Expected 72 joint-terrain strata with 300 trials each per seed")

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    centers = np.arange(len(ALPHAS))
    width = 0.23
    for index, (model, label, color) in enumerate(MODELS):
        means, sds = [], []
        for alpha, _ in ALPHAS:
            rates = [100 * pooled[(alpha, model, seed)][0] / pooled[(alpha, model, seed)][1]
                     for seed in range(5)]
            means.append(statistics.mean(rates))
            sds.append(statistics.stdev(rates))
        positions = centers + (index - 1) * width
        bars = ax.bar(positions, means, width=width * 0.94, color=color, label=label,
                      yerr=sds, error_kw={"elinewidth": 1.2, "capsize": 4,
                                           "capthick": 1.2, "ecolor": "#222222"},
                      edgecolor="white", linewidth=0.7)
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + 1.3,
                    f"{mean:.2f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(centers, [label for _, label in ALPHAS])
    ax.set_ylim(60, 100)
    ax.set_ylabel("Overall distance success rate (%)")
    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        path = OUTPUT / f"v11_overall_success_bars.{extension}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
