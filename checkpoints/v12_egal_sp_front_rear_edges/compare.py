"""Compare reproduced EGAL front/rear-edge evaluations with reference_eval/.

For each training seed, prints success rates (pooled distance successes / robots)
overall, per terrain, per faulted joint, and for stairs up with a front-calf
fault, at alpha 0.0 (complete failure) and 0.1 (severe partial failure):
reference, reproduced and the difference. The last section gives the
mean over training seeds next to EGAL SP's reference.

Usage: python checkpoints/v12_egal_sp_front_rear_edges/compare.py [--eval-seed 0] [TRAIN_SEED ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TERRAINS = (
    ("random_rough", "Rough"),
    ("grid", "Grid"),
    ("hf_pyramid_slope_inv", "Slope up"),
    ("hf_pyramid_slope", "Slope down"),
    ("pyramid_stairs_inv", "Stairs up"),
    ("pyramid_stairs", "Stairs down"),
)
JOINTS = [f"{leg}_{part}" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
# Robots per rate: 21,600 overall, 3,600 per terrain, 1,800 per joint, 300 for a
# stairs-up x joint cell. Differences beyond
# these are worth a look (simulator/GPU nondeterminism moves single cells by a few points).
FLAG_OVERALL = 1.5
FLAG_CELL = 6.0


def rates(csv: Path, eval_seed: int) -> dict[tuple[float, str], float]:
    frame = pd.read_csv(csv)
    frame = frame[frame.seed == eval_seed]
    out = {}
    for alpha in (0.0, 0.1):
        rows = frame[frame.fault_coefficient == alpha]

        def rate(selected: pd.DataFrame) -> float:
            return 100 * selected.num_distance_successes.sum() / max(selected.num_envs.sum(), 1)

        out[alpha, "All"] = rate(rows)
        for terrain, label in TERRAINS:
            out[alpha, label] = rate(rows[rows.terrain_cfg == terrain])
        for joint in JOINTS:
            out[alpha, joint] = rate(rows[rows.fault_joint == f"{joint}_joint"])
        stairs_up = rows[rows.terrain_cfg == "pyramid_stairs_inv"]
        for joint in ("FL_calf", "FR_calf"):
            out[alpha, f"Stairs up {joint}"] = rate(stairs_up[stairs_up.fault_joint == f"{joint}_joint"])
        out[alpha, "_rows"] = len(rows)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seeds", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--eval-seed", type=int, default=0)
    args = parser.parse_args()

    reproduced_all, reference_all, flags = {}, {}, []
    for seed in args.seeds:
        reference = rates(HERE / "reference_eval" / f"train_seed{seed}_eval_seed0.csv", 0)
        csv = (REPO / "logs/evaluation" / f"egal_frontrear_reproduce_train_seed{seed}_eval_seed{args.eval_seed}"
               / "rough_locomotion_lifetime.csv")
        if not csv.exists():
            print(f"train_seed{seed}: no results at {csv}")
            continue
        reproduced = rates(csv, args.eval_seed)
        reference_all[seed], reproduced_all[seed] = reference, reproduced
        print(f"\n=== train_seed{seed} (eval seed {args.eval_seed}; rows: "
              f"{reproduced[0.0, '_rows']}+{reproduced[0.1, '_rows']} of 72+72)")
        print(f"{'':20}{'ref a=0.0':>10}{'new':>8}{'diff':>7}   {'ref a=0.1':>10}{'new':>8}{'diff':>7}")
        for key in [k for (a, k) in reference if a == 0.0 and k != "_rows"]:
            cells = []
            for alpha in (0.0, 0.1):
                diff = reproduced[alpha, key] - reference[alpha, key]
                limit = FLAG_OVERALL if key == "All" else FLAG_CELL
                mark = " *" if abs(diff) > limit and args.eval_seed == 0 else "  "
                if mark.strip():
                    flags.append(f"train_seed{seed} alpha={alpha} {key}: {diff:+.1f}")
                cells.append(f"{reference[alpha, key]:10.1f}{reproduced[alpha, key]:8.1f}{diff:+7.1f}{mark}")
            print(f"{key:20}" + " ".join(cells))

    if reproduced_all:
        egal_sp = [rates(HERE / "reference_eval" / name, 0) for name in (
            "egal_sp_train_seed1_eval_seeds0to4.csv", "egal_sp_train_seed2_eval_seed0.csv",
            "egal_sp_train_seed3_eval_seed0.csv")]
        print(f"\n=== Mean over train seeds {sorted(reproduced_all)} vs EGAL SP reference (train seeds 1-3)")
        print(f"{'':20}{'front/rear new':>15}{'ref':>7}{'EGAL SP':>9}   (alpha 0.0 | alpha 0.1)")
        for key in ("All", "Grid", "Stairs up", "FL_hip", "RL_thigh", "FL_calf", "RL_calf", "Stairs up FL_calf"):
            cells = []
            for alpha in (0.0, 0.1):
                new = sum(r[alpha, key] for r in reproduced_all.values()) / len(reproduced_all)
                ref = sum(r[alpha, key] for r in reference_all.values()) / len(reference_all)
                base = sum(r[alpha, key] for r in egal_sp) / len(egal_sp)
                cells.append(f"{new:15.1f}{ref:7.1f}{base:9.1f}")
            print(f"{key:20}" + "  |".join(cells))

    if flags:
        print("\nDifferences above tolerance (overall > 1.5 points, single cell > 6 points):")
        print("\n".join(f"  {flag}" for flag in flags))
    elif reproduced_all and args.eval_seed == 0:
        print("\nAll reproduced rates are within tolerance of reference_eval/.")


if __name__ == "__main__":
    main()
