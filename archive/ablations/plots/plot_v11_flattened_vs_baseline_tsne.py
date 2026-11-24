"""Matched pooled-graph t-SNE for V11 EGAL baseline and flattened TCN."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT.parent / 'presentation/figs/v11_flattened_tcn_vs_egal_baseline_pooled_tsne'
SOURCES = (
    ('V11 EGAL baseline', ROOT / 'logs/evaluation/v11_egal_diagnostics/latents/equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz'),
    ('V11 flattened TCN EGAL', ROOT / 'logs/evaluation/v11_egal_tcn_joint4_base8_flatten_tsne/latents/equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz'),
)

def main():
    datasets = []
    for title, path in SOURCES:
        with np.load(path) as data:
            assert int(data['seed']) == 0 and float(data['fault_coefficient']) == 0.0
            assert np.array_equal(data['collect_steps'], [200])
            x = data['gcn_latent'].reshape(720, 32).copy()
            y = data['fault_labels'].reshape(720).copy()
            names = [str(name) for name in data['joint_names']]
        assert set(y) == set(range(12)) and all(np.sum(y == i) == 60 for i in range(12))
        datasets.append((title, x, y, names))
    assert datasets[0][3] == datasets[1][3]
    assert np.array_equal(datasets[0][2], datasets[1][2])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    cmap = plt.get_cmap('tab20')
    for ax, (title, x, y, _) in zip(axes, datasets):
        xy = TSNE(n_components=2, perplexity=30, init='pca', learning_rate='auto', random_state=42).fit_transform(x)
        ax.scatter(xy[:, 0], xy[:, 1], c=y, cmap=cmap, vmin=-0.5, vmax=11.5,
                   s=8, alpha=0.8, linewidths=0, rasterized=True)
        ax.set_title(title, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
    labels = [name.replace('_joint', '').replace('_', ' ') for name in datasets[0][3]]
    handles = [Line2D([0], [0], marker='o', linestyle='none', markersize=5,
                      color=cmap((i + 0.5) / 12), label=label)
               for i, label in enumerate(labels)]
    fig.legend(handles=handles, ncol=6, loc='lower center', bbox_to_anchor=(0.5, -0.045), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix('.pdf'), bbox_inches='tight')
    fig.savefig(OUTPUT.with_suffix('.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
