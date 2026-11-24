"""Plot matched V11 flattened-TCN and V12 side-pooled flat fault rollouts."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> dict:
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def save(fig, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(out / f'{stem}.png', dpi=250, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--v11-trace', required=True, type=Path)
    p.add_argument('--v12-trace', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    args = p.parse_args()
    a, b = load(args.v11_trace), load(args.v12_trace)
    for key in ('fault_joint', 'fault_coefficient', 'fault_time_s', 'joint_names', 'actual_joint_names', 'time_s', 'command_xy_mps'):
        if not np.allclose(a[key], b[key]) if np.issubdtype(np.asarray(a[key]).dtype, np.number) else not np.array_equal(a[key], b[key]):
            raise ValueError(f'Mismatched {key}')
    assert len(a['time_s']) == len(b['time_s']) == 500
    joint_names = [str(j) for j in a['actual_joint_names']]
    fault_joint = str(a['fault_joint'])
    fault_index = list(a['joint_names']).index(fault_joint)
    fault_time = float(a['fault_time_s'])
    models = ((a, 'V11 flattened TCN EGAL', '#0072B2'), (b, 'V12 deep-fault side-pooled EGAL', '#D55E00'))
    stem = 'v11_flattened_tcn_vs_v12_deep_fault_side_pooled_alpha_0.0'

    fig, axes = plt.subplots(3, 4, figsize=(12.8, 7.4), sharex=True, layout='constrained')
    for i, ax in enumerate(axes.flat):
        for data, label, color in models:
            valid = data['alive'].astype(bool) & (data['time_s'] < 10.0)
            ax.plot(data['time_s'][valid], data['joint_position_rad'][valid, 0, i], color=color, lw=1.1, label=label)
        ax.axvline(fault_time, color='0.4', ls=':', lw=1)
        ax.set_title(joint_names[i], fontsize=9)
        ax.grid(alpha=.2)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, bbox_to_anchor=(.5,-.04), fontsize=9)
    fig.supxlabel('Time (s)')
    fig.supylabel('Measured joint position (rad)')
    save(fig, args.output_dir, stem + '_12_joint_positions')

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7), sharex=True, layout='constrained')
    for data, label, color in models:
        valid = data['alive'].astype(bool) & (data['time_s'] < 10.0)
        t = data['time_s'][valid]
        axes[0].plot(t, data['measured_xy_mps'][valid,0], color=color, label=label)
        axes[1].plot(t, data['base_height_m'][valid], color=color, label=label)
        axes[2].plot(t, data['fault_probability'][valid,fault_index], color=color, label=label)
    axes[0].plot(a['time_s'], a['command_xy_mps'][:,0], 'k--', label='commanded $v_x$')
    axes[0].set_ylabel('Forward velocity (m/s)')
    axes[1].set_ylabel('Base height (m)')
    axes[2].set(xlabel='Time (s)', ylabel='FL calf fault probability', ylim=(-.03,1.03))
    for ax in axes:
        ax.axvline(fault_time, color='0.4', ls=':', lw=1)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    save(fig, args.output_dir, stem + '_velocity_height_probability')


if __name__ == '__main__':
    main()
