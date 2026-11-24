"""Summarize representative motor-deficit response times on FL calf traces."""

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    output = parser.parse_args().output_dir.resolve()
    rows = []
    for path in sorted((output / "timeseries").glob("equivgcn_FL_calf_joint_seed_0_fault_*.npz")):
        with np.load(path) as data:
            time = data["time_s"]
            predicted = data["fault_probability"][:, list(data["joint_names"]).index("FL_calf_joint")]
            alpha = float(data["fault_coefficient"])
            onset = float(data["fault_time_s"])
            alive = data["alive"].astype(bool)
            measured_vx = data["measured_xy_mps"][:, 0]
            commanded_vx = data["command_xy_mps"][:, 0]
        target = 1.0 - alpha
        post = np.flatnonzero(alive & (time >= onset))
        response = float("nan")
        threshold = 0.5 * target
        # Ten consecutive 50 Hz samples above half the true deficit.
        for start in post:
            stop = start + 10
            if stop <= len(time) and alive[start:stop].all() and np.all(predicted[start:stop] >= threshold):
                response = float(time[start] - onset)
                break
        steady = alive & (time >= onset + 1.0) & (time < 9.9)
        rows.append({
            "fault_coefficient": round(alpha, 3),
            "fault_joint": "FL_calf_joint",
            "response_threshold": threshold,
            "response_time_s": response,
            "steady_affected_deficit_mae": float(np.mean(np.abs(predicted[steady] - target))),
            "steady_mean_predicted_deficit": float(np.mean(predicted[steady])),
            "steady_mean_abs_vx_error_mps": float(np.mean(np.abs(measured_vx[steady] - commanded_vx[steady]))),
        })
    if not rows:
        raise FileNotFoundError("No flat traces found")
    path = output / "motor_deficit_response_FL_calf.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
