"""Plot faulted-node, flattened-graph, and actor-input t-SNE for FlatGCN4."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "logs/evaluation/v12_egal_deep_fault_flat_gcn4_tsne/latents"
OUTPUT = ROOT.parent / "presentation/figs/ablations/v12_deep_fault_flat_gcn4_tsne"
JOINT_NODE_IDS = {
    "FL_hip_joint": 1, "FL_thigh_joint": 2, "FL_calf_joint": 3,
    "RL_hip_joint": 4, "RL_thigh_joint": 5, "RL_calf_joint": 6,
    "FR_hip_joint": 8, "FR_thigh_joint": 9, "FR_calf_joint": 10,
    "RR_hip_joint": 11, "RR_thigh_joint": 12, "RR_calf_joint": 13,
}


def embedding(features: np.ndarray) -> np.ndarray:
    return TSNE(
        n_components=2, perplexity=50, init="pca", learning_rate="auto", random_state=0
    ).fit_transform(features)


def main() -> None:
    palette = plt.get_cmap("tab20").colors
    color_indices = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3)
    colors = [palette[i] for i in color_indices]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.5))
    saved = {}
    joint_names = None
    for row, alpha in enumerate((0.0, 0.1)):
        path = INPUT / f"equivgcn_steps_200-200_n1_seed_0_fault_{alpha:.1f}.npz"
        with np.load(path) as data:
            nodes = data["graph_nodes"][-1]
            actor_input = data["actor_input"][-1]
            labels = data["fault_labels"][-1]
            names = data["joint_names"]
        if nodes.shape != (720, 14, 4) or actor_input.shape != (720, 101):
            raise ValueError(f"Unexpected FlatGCN4 latent dimensions in {path}")
        if not np.allclose(nodes.reshape(720, 56), actor_input[:, 45:], atol=1e-6):
            raise ValueError("Actor input does not contain the flattened graph nodes")
        selected_nodes = np.array([JOINT_NODE_IDS[str(names[int(i)])] for i in labels])
        features = (
            ("Faulted-joint node (4D)", nodes[np.arange(720), selected_nodes]),
            ("Flattened graph (56D)", nodes.reshape(720, 56)),
            ("Full actor input (101D)", actor_input),
        )
        for col, (title, values) in enumerate(features):
            xy = embedding(values)
            saved[f"alpha_{alpha:.1f}_panel_{col + 1}_xy"] = xy
            ax = axes[row, col]
            for joint in range(12):
                mask = labels == joint
                ax.scatter(xy[mask, 0], xy[mask, 1], s=10, alpha=0.7,
                           color=colors[joint], rasterized=True)
            ax.set_title(f"{title}  ($\\alpha={alpha:.1f}$)")
            ax.set_xticks([])
            ax.set_yticks([])
        saved[f"alpha_{alpha:.1f}_fault_labels"] = labels
        joint_names = names
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[i],
                      markeredgecolor="none", markersize=7,
                      label=str(joint_names[i]).removesuffix("_joint").replace("_", " "))
               for i in range(12)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 0.01), title="Faulted joint")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT.with_suffix(".npz"), **saved, joint_names=joint_names)
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=220, bbox_inches="tight")
    print(OUTPUT.with_suffix(".pdf"))
    print(OUTPUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
