"""Compare pooled and node-preserving v11 EGAL graph representations."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "logs/evaluation/v11_egal_diagnostics"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--prefix", default="v11_egal")
    parser.add_argument("--pooled-only", action="store_true", help="Plot only the 32D mean-pooled graph latent")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    input_path = args.input or output / "latents/equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz"
    output.mkdir(parents=True, exist_ok=True)

    with np.load(input_path) as data:
        nodes = data["graph_nodes"][-1]
        pooled = data["gcn_latent"][-1]
        labels = data["fault_labels"][-1]
        names = data["joint_names"]
        checkpoint = str(data["checkpoint"])
    if not any(f"/{version}/" in checkpoint for version in ("v11", "v12")) or nodes.shape != (720, 14, 32):
        raise ValueError("Expected 720 v11/v12 EGAL samples with 14 nodes and 32 channels")
    if not np.allclose(nodes.mean(axis=1), pooled, atol=1e-5):
        raise ValueError("Saved node embeddings do not match the pooled representation")
    if len(np.unique(labels)) != 12 or any(np.count_nonzero(labels == i) != 60 for i in range(12)):
        raise ValueError("Expected 60 examples for each of 12 faulty joints")

    pooled_xy = TSNE(n_components=2, perplexity=50, init="pca", learning_rate="auto", random_state=0).fit_transform(pooled)

    if args.pooled_only:
        # Single-panel plot of the mean-pooled graph representation.
        np.savez_compressed(output / f"{args.prefix}_pooled_tsne.npz",
                            pooled_embedding=pooled_xy, fault_labels=labels,
                            joint_names=names, checkpoint=checkpoint)
        fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
        colors = plt.get_cmap("tab20", 12)
        for joint in range(12):
            mask = labels == joint
            ax.scatter(pooled_xy[mask, 0], pooled_xy[mask, 1], s=11, alpha=.75,
                       color=colors(joint), label=str(names[joint]), rasterized=True)
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", title=r"$\widetilde{\mathbf{z}}^\mathrm{G}_t$")
        handles, legend_labels = ax.get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8)
        for suffix, options in (("pdf", {}), ("png", {"dpi": 300})):
            path = output / f"{args.prefix}_pooled_tsne.{suffix}"
            fig.savefig(path, bbox_inches="tight", **options)
            print(path)
        plt.close(fig)
        return

    flattened = nodes.reshape(len(nodes), -1)
    prepool_xy = TSNE(n_components=2, perplexity=100, init="pca", learning_rate="auto", random_state=0).fit_transform(flattened)
    np.savez_compressed(output / f"{args.prefix}_prepool_tsne.npz", pooled_embedding=pooled_xy,
                        prepool_embedding=prepool_xy, graph_nodes=nodes,
                        fault_labels=labels, joint_names=names, checkpoint=checkpoint)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    colors = plt.get_cmap("tab20", 12)
    for ax, xy, title in zip(axes, (pooled_xy, prepool_xy),
                             (r"$\widetilde{\mathbf{z}}^\mathrm{G}_t$", "")):
        for joint in range(12):
            mask = labels == joint
            ax.scatter(xy[mask, 0], xy[mask, 1], s=11, alpha=.75,
                       color=colors(joint), label=str(names[joint]), rasterized=True)
        # ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", title=title)
        ax.set(title=title)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8)
    for suffix, options in (("pdf", {}), ("png", {"dpi": 250})):
        path = output / f"{args.prefix}_pooled_vs_prepool_tsne.{suffix}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
