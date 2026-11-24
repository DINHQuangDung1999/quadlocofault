"""Summarize per-joint fault classification from EGAL latent snapshots."""

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    latent_dir = args.output_dir / "latents"
    paths = sorted(latent_dir.glob("equivgcn_steps_200-200_n1_seed_0_fault_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No matching latent snapshots in {latent_dir}")

    rows = []
    for path in paths:
        with np.load(path) as data:
            probabilities = data["fault_probability"][-1]
            labels = data["fault_labels"][-1]
            names = [str(name) for name in data["joint_names"]]
            coefficient = float(data["fault_coefficient"])
            checkpoint = str(data["checkpoint"])
        if probabilities.shape != (720, 12) or labels.shape != (720,):
            raise ValueError(f"Unexpected fault-classification shape in {path}")
        predictions = probabilities.argmax(axis=1)
        for joint, joint_name in [(-1, "overall"), *enumerate(names)]:
            mask = np.ones(len(labels), dtype=bool) if joint == -1 else labels == joint
            true_probability = probabilities[np.flatnonzero(mask), labels[mask]]
            rows.append({
                "fault_coefficient": coefficient,
                "joint": joint_name,
                "num_samples": int(mask.sum()),
                "top1_accuracy": float((predictions[mask] == labels[mask]).mean()),
                "mean_true_fault_probability": float(true_probability.mean()),
                "checkpoint": checkpoint,
            })

    output_path = args.output_dir / "fault_classification_summary.csv"
    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output_path)
    for row in rows:
        if row["joint"] == "overall":
            print(f"alpha={row['fault_coefficient']:.1f}: top-1={row['top1_accuracy']:.3%}")


if __name__ == "__main__":
    main()
