"""Write the paper's per-terrain and per-joint V12 success tables as LaTeX.

Each cell pools distance successes over every evaluation row of that terrain
(or faulted joint) and every eval seed in the model's folder. The best value
in each column is set in bold.

Run from the repository root:
    python archive/offline/python/make_v12_paper_tables.py [--msppo DIR] [--front-rear] > tables.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EVALUATION = ROOT / "logs" / "evaluation"

BASELINES = [
    ("FT-Net", "v12_ftnet_baseline_all_joint_terrain_strata_seeds0to4"),
    ("DreamFLEX", "v12_dreamflex_baseline_all_joint_terrain_strata_seeds0to4"),
]
EGAL = ("EGAL (ours)", "v12_egal_deep_fault_side_pooled_all_joint_terrain_strata_seeds0to4")
FRONT_REAR = ("EGAL-FrontRear$^\\dagger$", "v12_egal_sp_front_rear_edges_all_joint_terrain_strata_seed0")
ABLATIONS = [
    ("EGAL-FullPool", "v12_egal_deep_fault_gcn3_mlp64_all_joint_terrain_strata_seeds0to4"),
    ("EGAL-NoFault", "v12_egal_no_fault_six_gcn_fresh_all_joint_terrain_strata_seeds0to4"),
    ("EGAL-NoSym-L", "v12_egal_deep_fault_no_sym_left_all_joint_terrain_strata_seeds0to4"),
    ("EGAL-NoSym-LR", "v12_egal_deep_fault_no_sym_both_all_joint_terrain_strata_seeds0to4"),
]
TERRAINS = (
    ("random_rough", "Rough"),
    ("grid", "Grid"),
    ("hf_pyramid_slope_inv", "Slope U"),
    ("hf_pyramid_slope", "Slope D"),
    ("pyramid_stairs_inv", "Stair U"),
    ("pyramid_stairs", "Stair D"),
)
JOINTS = [f"{leg}_{part}_joint" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
ALPHAS = ((0.0, "Complete failure $\\alpha=0.0$"), (0.1, "Severe partial failure $\\alpha=0.1$"))


def success_rates(directory: str) -> dict:
    frame = pd.read_csv(EVALUATION / directory / "rough_locomotion_lifetime.csv")
    print(f"% {directory}: {len(frame)} rows, eval seeds {sorted(frame.seed.unique())}", file=sys.stderr)
    rates = {}
    for alpha, _ in ALPHAS:
        rows = frame[frame.fault_coefficient == alpha]

        def rate(column: str, value: str) -> float:
            selected = rows[rows[column] == value]
            return 100 * selected.num_distance_successes.sum() / selected.num_envs.sum()

        rates[alpha, "terrain"] = [rate("terrain_cfg", terrain) for terrain, _ in TERRAINS]
        rates[alpha, "joint"] = [rate("fault_joint", joint) for joint in JOINTS]
    return rates


def table(models: list, rates: dict, kind: str) -> str:
    columns = len(TERRAINS) if kind == "terrain" else len(JOINTS)
    if kind == "terrain":
        header = "Model & " + " & ".join(label for _, label in TERRAINS) + " \\\\"
    else:
        header = ("Model\n& FL hip & FR hip & RL hip & RR hip\n& FL thigh & FR thigh & RL thigh & RR thigh\n"
                  "& FL calf & FR calf & RL calf & RR calf \\\\")
    lines = ["\\begin{tabular}{l" + "c" * columns + "}", "\\toprule", header, "\\midrule"]
    names = [model[0] for model in models if model]
    for alpha, label in ALPHAS:
        lines += [f"\\multicolumn{{{columns + 1}}}{{c}}{{{label}}} \\\\", "\\midrule"]
        best = [f"{max(rates[name][alpha, kind][i] for name in names):.2f}" for i in range(columns)]
        for model in models:
            if model is None:
                lines.append("\\addlinespace")
                continue
            cells = [f"{value:.2f}" for value in rates[model[0]][alpha, kind]]
            cells = [f"\\textbf{{{cell}}}" if cell == top else cell for cell, top in zip(cells, best)]
            if kind == "terrain":
                lines.append(f"{model[0]:<15} & " + " & ".join(cells) + " \\\\")
            else:
                lines.append(model[0] + "\n& " + "\n& ".join(" & ".join(cells[i:i + 4]) for i in (0, 4, 8)) + " \\\\")
        lines.append("\\midrule" if alpha == 0.0 else "\\bottomrule")
    return "\n".join(lines + ["\\end{tabular}%"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--msppo", default="v12_msppo_v4_all_joint_terrain_strata_seeds0to4",
                        help="Evaluation folder for the MS-PPO row.")
    parser.add_argument("--front-rear", action="store_true",
                        help="Add the EGAL-FrontRear row (training seed 1, eval seed 0) after EGAL.")
    args = parser.parse_args()
    models = [*BASELINES, ("MS-PPO", args.msppo), None, EGAL,
              *([FRONT_REAR] if args.front_rear else []), *ABLATIONS]
    rates = {model[0]: success_rates(model[1]) for model in models if model}
    print(table(models, rates, "terrain"))
    print()
    print(table(models, rates, "joint"))


if __name__ == "__main__":
    main()
