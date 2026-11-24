"""Plot matched V12 distance-success strata for the five comparison models."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT.parent / 'presentation' / 'figs' / 'v12_five_model_strata.pdf'
MODELS = (
    ('dreamflex_baseline', 'DreamFLEX', '#D55E00', 's'),
    ('ftnet_baseline', 'FTNet', '#009E73', 'D'),
    ('egal_baseline', 'EGAL baseline', '#777777', 'o'),
    ('egal_deep_fault_gcn3_mlp64', 'Deep-fault EGAL', '#0072B2', '^'),
    ('egal_deep_fault_side_pooled', 'Deep-fault + side pooling', '#CC79A7', 'v'),
)
JOINTS = [f'{leg}_{part}_joint' for part in ('hip', 'thigh', 'calf') for leg in ('FL', 'FR', 'RL', 'RR')]
TERRAINS = ['rough', 'grid', 'slope_up', 'slope_down', 'stairs_up', 'stairs_down']
TERRAIN_NAMES = ['Random rough', 'Grid', 'Uphill slope', 'Downhill slope', 'Uphill stairs', 'Downhill stairs']

# Pool success counts and trial counts, so every plotted rate is trial weighted.
data = defaultdict(lambda: [0, 0])
for model, _, _, _ in MODELS:
    path = ROOT / 'logs' / 'evaluation' / f'v12_{model}_all_joint_terrain_strata_seeds0to4' / 'rough_locomotion_lifetime.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 720, (model, len(rows))
    assert len({(r['fault_coefficient'], r['terrain'], r['fault_joint'], r['seed']) for r in rows}) == 720
    for r in rows:
        alpha, joint, terrain = r['fault_coefficient'], r['fault_joint'], r['terrain']
        for kind, category in (('joint', joint), ('terrain', terrain)):
            cell = data[(model, alpha, kind, category)]
            cell[0] += int(r['num_distance_successes'])
            cell[1] += int(r['num_envs'])

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.3), gridspec_kw={'width_ratios': [1.12, 1]}, sharex=True)
offsets = np.linspace(-0.28, 0.28, len(MODELS))
for row, alpha in enumerate(('0.0', '0.1')):
    for col, (kind, categories, labels) in enumerate((
        ('joint', JOINTS, [f'{j[:2]} {j.split("_")[1]}' for j in JOINTS]),
        ('terrain', TERRAINS, TERRAIN_NAMES),
    )):
        ax = axes[row, col]
        y = np.arange(len(categories))
        for offset, (model, label, color, marker) in zip(offsets, MODELS):
            rates = [100 * data[(model, alpha, kind, c)][0] / data[(model, alpha, kind, c)][1] for c in categories]
            assert all(data[(model, alpha, kind, c)][1] == (9000 if kind == 'joint' else 18000) for c in categories)
            ax.plot(rates, y + offset, marker=marker, linestyle='none', color=color, markersize=5.5, label=label)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 102)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.grid(axis='x', color='0.88', linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(('By faulty joint' if col == 0 else 'By terrain') + rf'  ($\alpha={alpha}$)', fontsize=13, pad=7)
        if row == 1:
            ax.set_xlabel('Distance success (%)')
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.015))
fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=2.0, w_pad=2.3)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix('.png'), dpi=180)
print(OUT)
