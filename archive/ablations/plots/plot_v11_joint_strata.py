"""Plot v11 distance success by fault joint and terrain for each fault strength."""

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

MODELS = ("EquivGCN", "FLEX", "FTNet")
MODEL_LABELS = {"EquivGCN": "EGAL", "FLEX": "DreamFLEX", "FTNet": "FT-Net"}
COLORS = {"EquivGCN": "#0072B2", "FLEX": "#D55E00", "FTNet": "#009E73"}
MARKERS = {"EquivGCN": "o", "FLEX": "s", "FTNet": "D"}
OFFSETS = {"EquivGCN": -0.22, "FLEX": 0.0, "FTNet": 0.22}
TERRAINS = (
    ("rough", "Random rough"),
    ("grid", "Grid"),
    ("slope_up", "Uphill slope"),
    ("slope_down", "Downhill slope"),
    ("stairs_up", "Uphill stairs"),
    ("stairs_down", "Downhill stairs"),
)
JOINTS = tuple(
    f"{leg}_{joint}_joint"
    for joint in ("hip", "thigh", "calf")
    for leg in ("FL", "FR", "RL", "RR")
)
JOINT_LABELS = tuple(f"{joint[:2]} {joint.split('_')[1]}" for joint in JOINTS)


def load_seed_rates() -> dict[tuple[str, str, str, str], list[float]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    with INPUT.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["fault_coefficient"],
                row["terrain"],
                row["fault_joint"],
                row["model"],
            )
            grouped[key].append(float(row["distance_success_rate"]) * 100.0)

    expected = len(MODELS) * len(TERRAINS) * len(JOINTS) * 2
    if len(grouped) != expected or any(len(values) != 5 for values in grouped.values()):
        raise ValueError("Expected five evaluation seeds in every model/terrain/joint/fault stratum.")
    return grouped


def make_plot(coefficient: str, grouped: dict[tuple[str, str, str, str], list[float]]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 12.2), sharex=True, sharey=True)
    y = np.arange(len(JOINTS))

    for ax, (terrain, title) in zip(axes.flat, TERRAINS):
        for model in MODELS:
            summaries = [
                grouped[(coefficient, terrain, joint, model)]
                for joint in JOINTS
            ]
            means = [statistics.mean(values) for values in summaries]
            sds = [statistics.stdev(values) for values in summaries]
            ax.errorbar(
                means,
                y + OFFSETS[model],
                xerr=sds,
                fmt=MARKERS[model],
                color=COLORS[model],
                markersize=4.5,
                elinewidth=1.2,
                capsize=2.4,
                capthick=1.0,
                linestyle="none",
                label=MODEL_LABELS[model],
            )
        ax.set_title(title)
        ax.set_xlim(-2, 102)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yticks(y, JOINT_LABELS)
        ax.invert_yaxis()
        ax.axhline(3.5, color="0.8", linewidth=0.8)
        ax.axhline(7.5, color="0.8", linewidth=0.8)
        ax.grid(axis="x", color="0.88", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[-1, :]:
        ax.set_xlabel("Distance success rate (%)")

    title = "Complete failure" if coefficient == "0.0" else "Severe partial failure"
    fig.suptitle(f"V11: success by faulty joint and terrain — {title} ($\\alpha={coefficient}$)", y=0.995, fontsize=15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False)
    fig.text(
        0.5, 0.006,
        "Points: mean across five evaluation seeds; whiskers: sample standard deviation. "
        "Each seed uses 300 environments per joint stratum.",
        ha="center", va="bottom", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.945), h_pad=2.2, w_pad=2.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / f"v11_joint_strata_alpha_{coefficient}"
    pdf_path = Path(f"{stem}.pdf")
    png_path = Path(f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(pdf_path)
    print(png_path)


if __name__ == "__main__":
    data = load_seed_rates()
    for alpha in ("0.0", "0.1"):
        make_plot(alpha, data)
