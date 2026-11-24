"""Plot the three fault-detection GCN stages for the deep-fault EGAL run."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "logs/evaluation/v11_egal_deep_fault_tsne"
INPUT = OUTPUT / "latents/equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz"
JOINT_NODES = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]


def mean_pairwise_cosine(nodes: np.ndarray) -> float:
    joint_nodes = nodes[:, JOINT_NODES, :]
    unit = joint_nodes / (np.linalg.norm(joint_nodes, axis=-1, keepdims=True) + 1e-12)
    similarities = np.einsum("bid,bjd->bij", unit, unit)
    off_diagonal = (similarities.sum(axis=(1, 2)) - np.trace(similarities, axis1=1, axis2=2)) / (12 * 11)
    return float(off_diagonal.mean())


def main() -> None:
    with np.load(INPUT) as data:
        layers = data["fault_graph_layers"][-1]
        labels = data["fault_labels"][-1]
        names = data["joint_names"]
    if layers.shape != (4, 720, 14, 32):
        raise ValueError(f"Unexpected fault-head feature shape: {layers.shape}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained")
    colors = plt.get_cmap("tab20", 12)
    embeddings = []
    for layer_number, ax in enumerate(axes, start=1):
        nodes = layers[layer_number]
        xy = TSNE(n_components=2, perplexity=100, init="pca", learning_rate="auto", random_state=0).fit_transform(nodes.reshape(720, -1))
        embeddings.append(xy)
        for joint in range(12):
            mask = labels == joint
            ax.scatter(xy[mask, 0], xy[mask, 1], s=10, alpha=0.75,
                       color=colors(joint), label=str(names[joint]), rasterized=True)
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2",
               title=f"Fault GCN {layer_number} · mean node cosine {mean_pairwise_cosine(nodes):.2f}")
    handles, legend_labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    for suffix, options in (("pdf", {}), ("png", {"dpi": 250})):
        path = OUTPUT / f"v11_egal_deep_fault_layers_tsne.{suffix}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    plt.close(fig)
    np.savez_compressed(OUTPUT / "v11_egal_deep_fault_layers_tsne.npz",
                        embeddings=np.stack(embeddings), fault_labels=labels,
                        joint_names=names)


if __name__ == "__main__":
    main()
