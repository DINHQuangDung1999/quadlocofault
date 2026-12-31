"""Report joint fault AP and motor-deficit error from fixed-strength latent evaluations."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    rows = []
    for path in sorted((output / "latents").glob("equivgcn_*.npz")):
        with np.load(path) as data:
            detection = data["fault_probability"][-1]
            deficit = 1.0 / (1.0 + np.exp(-data["motor_deficit_logits"][-1]))
            target = data["fault_mask"][-1].astype(bool)
            strength = float(data["fault_coefficient"])
            names = data["joint_names"]
        if detection.shape != target.shape or deficit.shape != target.shape:
            raise ValueError(f"Prediction and target shapes differ in {path}")
        ap = [average_precision_score(target[:, j], detection[:, j]) for j in range(12)]
        affected_error = np.abs(deficit[target] - (1.0 - strength))
        row = {
            "fault_coefficient": round(strength, 3),
            "samples": len(target),
            "fault_map": float(np.mean(ap)),
            "fault_top1_accuracy": float(np.mean(detection.argmax(axis=1) == target.argmax(axis=1))),
            "affected_deficit_mae": float(affected_error.mean()),
            "affected_deficit_within_0_1": float(np.mean(affected_error <= 0.1)),
        }
        row.update({f"ap_{str(names[j])}": float(ap[j]) for j in range(12)})
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No latent snapshots found in {output / 'latents'}")
    result = output / "joint_fault_strength_by_alpha.csv"
    with result.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(result)


if __name__ == "__main__":
    main()
