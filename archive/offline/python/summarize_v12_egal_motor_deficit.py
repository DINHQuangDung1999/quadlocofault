"""Summarize fixed-strength, post-fault EGAL motor-deficit snapshots."""

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--checkpoint-fragment", default="/v12/egal_motor_deficit/")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    rows = []
    for path in sorted((output / "latents").glob("equivgcn_*.npz")):
        with np.load(path) as data:
            predicted = data["fault_probability"][-1]
            selected = data["fault_mask"][-1].astype(bool)
            strength = float(data["fault_coefficient"])
            checkpoint = str(data["checkpoint"])
        if args.checkpoint_fragment not in checkpoint:
            raise ValueError(f"Unexpected checkpoint in {path}: {checkpoint}")
        if predicted.shape != (720, 12) or not np.all(selected.sum(axis=1) == 1):
            raise ValueError(f"Expected 720 single-fault examples in {path}")
        target = np.where(selected, 1.0 - strength, 0.0)
        actual = selected.argmax(axis=1)
        affected_prediction = predicted[np.arange(len(predicted)), actual]
        rows.append({
            "fault_coefficient": round(strength, 3),
            "samples": len(predicted),
            "affected_deficit_target": 1.0 - strength,
            "affected_deficit_mae": float(np.mean(np.abs(affected_prediction - (1.0 - strength)))),
            "affected_deficit_rmse": float(np.sqrt(np.mean((affected_prediction - (1.0 - strength)) ** 2))),
            "healthy_joint_mean_predicted_deficit": float(np.mean(predicted[~selected])),
            "healthy_joint_mae": float(np.mean(np.abs(predicted[~selected] - target[~selected]))),
            "top1_fault_joint_accuracy": float(np.mean(predicted.argmax(axis=1) == actual)),
            "affected_within_0_1": float(np.mean(np.abs(affected_prediction - (1.0 - strength)) <= 0.1)),
        })
    if not rows:
        raise FileNotFoundError(f"No latent snapshots in {output / 'latents'}")
    path = output / "motor_deficit_by_alpha.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
