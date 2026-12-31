"""Compare V12 models across training seeds on eval seed 0.

For each model and training seed, pools distance successes over all rows of
the evaluation CSV (fault joints x terrains) at alpha 0.0 and 0.1, and prints
the overall, per-terrain, per-joint and stairs-up front-calf success rates,
followed by the per-model mean and sample standard deviation.

Run from the repository root:
    python archive/offline/python/summarize_v12_training_seeds.py [--csv OUT.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EVALUATION = ROOT / "logs" / "evaluation"

# Training seeds 1, 2, 3 for each model. Seed-1 folders that hold several eval
# seeds are filtered to eval seed 0.
MODELS = {
    "EGAL SP": (
        "v12_egal_deep_fault_side_pooled_all_joint_terrain_strata_seeds0to4",
        "v12_egal_sp_train_seed2_all_joint_terrain_strata_seed0",
        "v12_egal_sp_train_seed3_all_joint_terrain_strata_seed0",
    ),
    "EGAL front/rear": (
        "v12_egal_sp_front_rear_edges_all_joint_terrain_strata_seed0",
        "v12_egal_sp_front_rear_edges_train_seed2_all_joint_terrain_strata_seed0",
        "v12_egal_sp_front_rear_edges_train_seed3_all_joint_terrain_strata_seed0",
    ),
    "MS-PPO v4": (
        "v12_msppo_v4_all_joint_terrain_strata_seeds0to4",
        "v12_msppo_v4_train_seed2_all_joint_terrain_strata_seed0",
        "v12_msppo_v4_train_seed3_all_joint_terrain_strata_seed0",
    ),
    "MS-PPO v2": (
        "v12_msppo_v2_all_joint_terrain_strata_seeds0to4",
        "v12_msppo_v2_train_seed2_all_joint_terrain_strata_seed0",
        "v12_msppo_v2_train_seed3_all_joint_terrain_strata_seed0",
    ),
}
TERRAINS = (
    ("random_rough", "Rough"),
    ("grid", "Grid"),
    ("hf_pyramid_slope_inv", "Slope up"),
    ("hf_pyramid_slope", "Slope down"),
    ("pyramid_stairs_inv", "Stairs up"),
    ("pyramid_stairs", "Stairs down"),
)
JOINTS = [f"{leg}_{part}" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
STAIRS_UP_CALVES = ("FL_calf", "FR_calf")


def rate(rows: pd.DataFrame) -> float:
    return 100 * rows.num_distance_successes.sum() / rows.num_envs.sum()


def seed_metrics(directory: str, alpha: float) -> dict[str, float]:
    frame = pd.read_csv(EVALUATION / directory / "rough_locomotion_lifetime.csv")
    rows = frame[(frame.seed == 0) & (frame.fault_coefficient == alpha)]
    metrics = {"All": rate(rows)}
    metrics |= {label: rate(rows[rows.terrain_cfg == terrain]) for terrain, label in TERRAINS}
    metrics |= {joint: rate(rows[rows.fault_joint == f"{joint}_joint"]) for joint in JOINTS}
    stairs_up = rows[rows.terrain_cfg == "pyramid_stairs_inv"]
    metrics |= {
        f"Stairs up {joint}": rate(stairs_up[stairs_up.fault_joint == f"{joint}_joint"])
        for joint in STAIRS_UP_CALVES
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, help="Also write the long-format table here.")
    args = parser.parse_args()

    records = []
    for model, directories in MODELS.items():
        for seed, directory in enumerate(directories, start=1):
            for alpha in (0.0, 0.1):
                for metric, value in seed_metrics(directory, alpha).items():
                    records.append({"model": model, "train_seed": seed, "alpha": alpha,
                                    "metric": metric, "success_percent": value})
    table = pd.DataFrame(records)
    metrics = list(dict.fromkeys(table.metric))

    for alpha, title in ((0.0, "Complete failure (alpha = 0.0)"), (0.1, "Severe partial failure (alpha = 0.1)")):
        wide = table[table.alpha == alpha].pivot_table(
            index="metric", columns=["model", "train_seed"], values="success_percent"
        ).reindex(metrics)[list(MODELS)]
        means = pd.concat({model: wide[model].mean(axis=1) for model in MODELS}, axis=1)
        print(f"\n=== {title}: per training seed")
        print(wide.round(1).to_string())
        print(f"\n=== {title}: mean over training seeds")
        print(means.round(1).to_string())
        overall = wide.loc["All"]
        print("\nAll (mean ± sample std): " + ", ".join(
            f"{model} {overall[model].mean():.1f} ± {np.std(overall[model], ddof=1):.1f}" for model in MODELS
        ))

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.csv, index=False)
        print(args.csv)


if __name__ == "__main__":
    main()
