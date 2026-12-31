"""Compare fault probabilities, touchdown rate and action rate when stuck vs moving.

Reads ``trace_alpha*_seed*.pt`` files written by ``eval.py --rollout_trace``
(see ``archive/ablations/bash/run_v12_stairs_up_calf_probes.sh trace``).

A robot step is "stuck" when it advanced less than 0.10 m over the previous
2 s and has not yet reached the 3.75 m target; "moving" when it advanced more
than 0.50 m. Action rates are in raw policy units per second (the Go2 joint
action scale is 0.25 rad per unit).

Usage: python archive/offline/python/analyze_v12_stairs_up_stall.py TRACE.pt [TRACE.pt ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

# Isaac joint order is grouped by joint type: hips, thighs, calves for FL, FR, RL, RR.
JOINTS = [f"{leg}_{part}" for part in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]
FRONT = [0, 1, 4, 5, 8, 9]
REAR = [2, 3, 6, 7, 10, 11]
WINDOW_S = 2.0
STUCK_M = 0.10
MOVING_M = 0.50
TARGET_M = 3.75


def load(path: Path) -> dict:
    data = torch.load(path)
    dt = data["dt"]
    window = round(WINDOW_S / dt)
    progress = data["progress"].float().numpy()
    active = data["active"].numpy()
    actions = data["action"].float().numpy()
    delta = np.full_like(progress, np.nan)
    delta[window:] = progress[window:] - progress[:-window]
    reached = np.maximum.accumulate(progress, axis=0) >= TARGET_M
    stuck = active & (delta < STUCK_M) & ~reached
    moving = active & (delta > MOVING_M) & ~reached
    stuck[:window] = moving[:window] = False
    action_rate = np.zeros_like(actions)
    action_rate[1:] = np.abs(actions[1:] - actions[:-1])
    return {
        "dt": dt,
        "window": window,
        "stuck": stuck,
        "moving": moving,
        "prob": data["prob"].float().numpy() if "prob" in data else None,
        "action": actions,
        "action_rate": action_rate,
        "touchdown": data["touchdown"].numpy(),
    }


def summarize(name: str, data: dict) -> None:
    print(f"\n### {name}")
    dt = data["dt"]
    for state in ("moving", "stuck"):
        mask = data[state]
        if not mask.any():
            print(f"  {state}: none")
            continue
        share = 100 * mask.sum() / mask.size
        touch_front = data["touchdown"][:, :, :2][mask].mean() / dt
        touch_rear = data["touchdown"][:, :, 2:][mask].mean() / dt
        rate_front = data["action_rate"][:, :, FRONT][mask].mean() / dt
        rate_rear = data["action_rate"][:, :, REAR][mask].mean() / dt
        magnitude_rear = np.abs(data["action"][:, :, REAR][mask]).mean()
        print(
            f"  {state:7} share={share:5.1f}%  touchdowns/foot/s front={touch_front:.2f} rear={touch_rear:.2f}  "
            f"action rate (units/s) front={rate_front:.1f} rear={rate_rear:.1f}  |a| rear={magnitude_rear:.2f}"
        )
        if data["prob"] is not None:
            probabilities = data["prob"][mask].mean(0)
            print("          p_fault: " + "  ".join(f"{j}={p:.2f}" for j, p in zip(JOINTS, probabilities)))


def onset(data: dict) -> None:
    """Mean fault probability around the first stall of each robot."""
    if data["prob"] is None:
        return
    stuck, window = data["stuck"], data["window"]
    steps, robots = stuck.shape
    rows = []
    for robot in range(robots):
        if not stuck[:, robot].any():
            continue
        start = int(np.argmax(stuck[:, robot])) - window  # the flag lags the stall by one window
        if start - window < 0 or start + 3 * window >= steps:
            continue
        rows.append(np.stack([data["prob"][start + k * window // 2, robot] for k in range(-2, 7)]))
    if not rows:
        return
    mean = np.mean(rows, 0)
    print(f"  onset-aligned mean p_fault ({len(rows)} robots), stall starts at 0 s:")
    print("    t(s)     " + " ".join(f"{k * WINDOW_S / 2:+5.1f}" for k in range(-2, 7)))
    for index, joint in enumerate(JOINTS):
        print(f"    {joint:8} " + " ".join(f"{value:5.2f}" for value in mean[:, index]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    for path in parser.parse_args().traces:
        data = load(path)
        summarize(f"{path.parent.name} {path.name}", data)
        onset(data)


if __name__ == "__main__":
    main()
