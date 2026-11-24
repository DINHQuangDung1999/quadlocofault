"""Summarize matched v9.2/v9.3 flat rollouts with per-joint traces."""

import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(path: Path, version: str, fault_joint: str) -> list[dict]:
    with np.load(path) as data:
        time = data["time_s"]
        dt = float(np.median(np.diff(time)))
        target = data["joint_target_rad"]
        position = data["joint_position_rad"]
        velocity = data["joint_velocity_rad_s"]
        alive = data["all_alive"]
        names = data["actual_joint_names"].tolist()
        fault_time = float(data["fault_time_s"])
        first_difference = np.abs(np.diff(target, axis=0))
        second_difference = np.abs(np.diff(target, n=2, axis=0))
        rows = []
        for window, start, end in (
            ("before", 0.5, fault_time),
            ("onset", fault_time, fault_time + 0.2),
            ("after", fault_time + 0.2, 10.0),
        ):
            for joint_index, joint_name in enumerate(names):
                # Exclude reset trajectories; report fault onset separately.
                valid = alive[2:] & (time[2:, None] >= start) & (time[2:, None] < end)
                def values(array):
                    return array[valid]
                step = values(first_difference[1:, :, joint_index])
                jerk = values(second_difference[:, :, joint_index])
                speed = values(np.abs(velocity[2:, :, joint_index]))
                tracking = values(np.abs(position[2:, :, joint_index] - target[2:, :, joint_index]))
                if not len(step):
                    continue
                rows.append({
                    "version": version, "fault_joint": fault_joint, "window": window,
                    "joint": joint_name, "samples": len(step),
                    "target_step_mean_rad": float(step.mean()),
                    "target_step_p95_rad": float(np.percentile(step, 95)),
                    "target_step_p99_rad": float(np.percentile(step, 99)),
                    "target_second_diff_p95_rad": float(np.percentile(jerk, 95)),
                    "joint_speed_p95_rad_s": float(np.percentile(speed, 95)),
                    "target_tracking_error_mean_rad": float(tracking.mean()),
                    "dt_s": dt,
                })
        return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    rows = []
    for joint in ("FL_hip_joint", "FL_calf_joint"):
        for version in ("v92", "v93"):
            paths = list((args.output_dir / joint / version / "timeseries").glob("*.npz"))
            if len(paths) != 1:
                raise RuntimeError(f"Expected one trace for {joint} {version}, found {paths}")
            rows.extend(summarize(paths[0], version, joint))
    output = args.output_dir / "joint_summary.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")
    print("Post-fault target step p95 (rad), averaged across all joints:")
    for joint in ("FL_hip_joint", "FL_calf_joint"):
        for version in ("v92", "v93"):
            selected = [row["target_step_p95_rad"] for row in rows
                        if row["fault_joint"] == joint and row["version"] == version and row["window"] == "after"]
            print(f"  {joint} {version}: {np.mean(selected):.5f}")


if __name__ == "__main__":
    main()
