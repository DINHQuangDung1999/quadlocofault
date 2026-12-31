"""Average V12 Success across matched fault, terrain, and seed strata."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT.parent / "presentation" / "figs" / "ablations"
MODELS = (
    ("FT-Net", "v12_ftnet_baseline_all_joint_terrain_strata_seeds0to4", "#929292"),
    ("DreamFLEX", "v12_dreamflex_baseline_all_joint_terrain_strata_seeds0to4", "#666666"),
    ("MS-PPO", "v12_msppo_v4_all_joint_terrain_strata_seeds0to4", "#009E73"),
    ("EGAL (ours)", "v12_egal_deep_fault_side_pooled_all_joint_terrain_strata_seeds0to4", "#0072B2"),
    ("EGAL-FullPool", "v12_egal_deep_fault_gcn3_mlp64_all_joint_terrain_strata_seeds0to4", "#56B4E9"),
    ("EGAL-NoFault", "v12_egal_no_fault_six_gcn_fresh_all_joint_terrain_strata_seeds0to4", "#CC79A7"),
    ("EGAL-NoSym-L", "v12_egal_deep_fault_no_sym_left_all_joint_terrain_strata_seeds0to4", "#D55E00"),
    ("EGAL-NoSym-LR", "v12_egal_deep_fault_no_sym_both_all_joint_terrain_strata_seeds0to4", "#E69F00"),
)
ALPHAS = ((0.0, "Complete failure  ($\\alpha=0.0$)"),
          (0.1, "Severe partial failure  ($\\alpha=0.1$)"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    output = parser.parse_args().output_dir
    rows = []
    for label, directory, _ in MODELS:
        source = ROOT / "logs" / "evaluation" / directory / "rough_locomotion_lifetime.csv"
        with source.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if len(records) != 720:
            raise ValueError(f"Expected 720 matched strata in {source}; found {len(records)}")
        for alpha, _ in ALPHAS:
            selected = [r for r in records if float(r["fault_coefficient"]) == alpha]
            strata = {(r["terrain"], r["fault_joint"], int(r["seed"])) for r in selected}
            if len(selected) != 360 or len(strata) != 360:
                raise ValueError(f"Incomplete matched strata for {label}, alpha={alpha}")
            successes = sum(int(r["num_distance_successes"]) for r in selected)
            trials = sum(int(r["num_envs"]) for r in selected)
            rows.append({"model": label, "alpha": alpha, "successes": successes,
                         "trials": trials, "success_rate_percent": 100 * successes / trials})

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "v12_egal_ablation_average_success.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Tinos is the installed Times New Roman-compatible serif face.
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Tinos"],
                         "font.size": 12, "axes.titlesize": 12,
                         "axes.labelsize": 12, "xtick.labelsize": 12,
                         "ytick.labelsize": 12, "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharex=True, sharey=True,
                             layout="constrained")
    y = np.arange(len(MODELS))
    for ax, (alpha, title) in zip(axes, ALPHAS):
        values = [next(r["success_rate_percent"] for r in rows
                       if r["model"] == label and r["alpha"] == alpha)
                  for label, _, _ in MODELS]
        bars = ax.barh(y, values, color=[color for _, _, color in MODELS],
                       height=0.66, edgecolor="white", linewidth=0.6)
        for bar, value in zip(bars, values):
            ax.text(value + 0.9, bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f}%", va="center", fontsize=12)
        ax.set(yticks=y, yticklabels=[label for label, _, _ in MODELS],
               xlim=(0, 108), xlabel="Success rate (%)", title=title)
        ax.invert_yaxis()
        ax.set_xticks(np.arange(0, 101, 20))
        ax.grid(axis="x", color="0.88", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for extension, options in (("pdf", {}), ("png", {"dpi": 300})):
        path = output / f"v12_egal_ablation_average_success.{extension}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    print(csv_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
