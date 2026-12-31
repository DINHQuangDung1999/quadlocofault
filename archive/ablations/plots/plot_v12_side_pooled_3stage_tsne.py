"""Show three successive side-pooled graph representations, ending at 64D."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    ROOT / "logs/evaluation/v12_egal_deep_fault_side_pooled_tsne/latents"
    / "equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz"
)
DEFAULT_OUTPUT_DIR = ROOT.parent / "presentation/figs/ablations"


def embed(values: np.ndarray, perplexity: float = 50.0) -> np.ndarray:
    return TSNE(
        n_components=2, perplexity=perplexity, init="pca",
        learning_rate="auto", random_state=0,
    ).fit_transform(values)


def scatter_joints(ax, xy, labels, colors, title, size=12, alpha=0.7):
    for joint in range(12):
        mask = labels == joint
        ax.scatter(xy[mask, 0], xy[mask, 1], s=size, alpha=alpha,
                   color=colors[joint], rasterized=True)
    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Tinos"],
                         "font.size": 13, "pdf.fonttype": 42, "ps.fonttype": 42})
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with np.load(args.input) as data:
        nodes = data["graph_nodes"][-1]
        actor_input = data["actor_input"][-1]
        labels = data["fault_labels"][-1]
        names = data["joint_names"]
        checkpoint = str(data["checkpoint"])
    if nodes.shape != (720, 14, 32) or actor_input.shape != (720, 109):
        raise ValueError("Expected 720 samples with 14×32 graph nodes and 109D actor input")
    left = nodes[:, :7].mean(axis=1)
    right = nodes[:, 7:].mean(axis=1)
    concat = np.concatenate((left, right), axis=1)
    if not np.allclose(concat, actor_input[:, 45:], atol=1e-6):
        raise ValueError("Saved actor input does not contain the two side-pooled readouts")

    joint_node_ids = {
        "FL_hip_joint": 1, "FL_thigh_joint": 2, "FL_calf_joint": 3,
        "RL_hip_joint": 4, "RL_thigh_joint": 5, "RL_calf_joint": 6,
        "FR_hip_joint": 8, "FR_thigh_joint": 9, "FR_calf_joint": 10,
        "RR_hip_joint": 11, "RR_thigh_joint": 12, "RR_calf_joint": 13,
    }
    selected_nodes = np.array([joint_node_ids[str(names[int(i)])] for i in labels])
    node_values = nodes[np.arange(len(nodes)), selected_nodes]
    left_fault = np.array([str(names[int(i)]).startswith(("FL_", "RL_")) for i in labels])
    side_values = np.where(left_fault[:, None], left, right)
    if not (node_values.shape == side_values.shape == (720, 32)):
        raise ValueError("Expected one 32D pre-pooling node and one 32D side pool per sample")

    node_xy = embed(node_values)
    side_xy = embed(side_values)
    concat_xy = embed(concat)
    np.savez_compressed(
        output / "v12_deep_fault_side_pooled_3stage_tsne.npz",
        prepool_xy=node_xy, side_pool_xy=side_xy,
        concat64_xy=concat_xy,
        prepool_features=node_values, side_pool_features=side_values,
        concat64_features=concat,
        fault_labels=labels, joint_names=names, checkpoint=checkpoint,
    )

    palette = plt.get_cmap("tab20").colors
    color_indices = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3)
    colors = [palette[i] for i in color_indices]
    fig, axes = plt.subplots(1, 3, figsize=(8, 3))
    fig.subplots_adjust(left=0.025, right=0.99, top=0.88, bottom=0.27,
                        wspace=0.08)
    scatter_joints(axes[0], node_xy, labels, colors,
                   r"$\mathbf{z}^{\mathrm{G},(2)}_{t,j}$")
    scatter_joints(axes[1], side_xy, labels, colors,
                   r"$\widetilde{\mathbf{z}}^{\mathrm{G}}_{t,L/R}$")
    scatter_joints(axes[2], concat_xy, labels, colors,
                   r"$[\widetilde{\mathbf{z}}^{\mathrm{G}}_{t,L},\,\widetilde{\mathbf{z}}^{\mathrm{G}}_{t,R}]$")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[i],
                      markeredgecolor="none", markersize=7,
                      label=str(names[i]).removesuffix("_joint").replace("_", " "))
               for i in range(12)]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, 0.015), fontsize=12, frameon=False)
    for extension, options in (("pdf", {}), ("png", {"dpi": 250})):
        path = output / f"v12_deep_fault_side_pooled_3stage_tsne.{extension}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
