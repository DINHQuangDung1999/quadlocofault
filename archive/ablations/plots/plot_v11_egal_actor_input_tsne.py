"""Plot the 77D direct-branch input to EGAL's pooled action MLP."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "logs/evaluation/v11_egal_tcn_joint4_base8_flatten_actor_input_tsne"


def normalize_block(block: np.ndarray, mode: str) -> np.ndarray:
    """Center a block and give its varying coordinates unit total variance."""
    centered = block - block.mean(axis=0, keepdims=True)
    if mode == "feature":
        feature_std = centered.std(axis=0, keepdims=True)
        active = feature_std > 1e-8
        centered = centered / np.where(active, feature_std, 1.0)
        centered[:, ~active[0]] = 0.0
    total_std = np.sqrt(np.square(centered.std(axis=0)).sum())
    return centered / max(float(total_std), 1e-8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--prefix", default="v11_egal_tcn_joint4_base8_flatten_actor_input")
    parser.add_argument("--normalization", choices=("none", "block", "feature"), default="none",
                        help="Balance the observation and graph blocks; 'feature' also z-scores each coordinate")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    input_path = args.input or output / "latents/equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz"
    output.mkdir(parents=True, exist_ok=True)
    with np.load(input_path) as data:
        actor_input = data["actor_input"][-1]
        policy_observation = data["policy_observation"][-1]
        pooled = data["gcn_latent"][-1]
        labels = data["fault_labels"][-1]
        names = data["joint_names"]
        checkpoint = str(data["checkpoint"])

    if actor_input.shape != (720, 77) or policy_observation.shape != (720, 45) or pooled.shape != (720, 32):
        raise ValueError("Expected 720 samples with 45D observations and 32D pooled graph features")
    if not np.allclose(actor_input, np.concatenate((policy_observation, pooled), axis=-1), atol=1e-6):
        raise ValueError("Saved actor input does not match [o_t, pooled graph]")
    if len(np.unique(labels)) != 12 or any(np.count_nonzero(labels == joint) != 60 for joint in range(12)):
        raise ValueError("Expected 60 samples for each of 12 faulty joints")

    features = actor_input
    name_suffix = ""
    title = "Actor input: current observation + pooled graph (77D)"
    if args.normalization != "none":
        features = np.concatenate((normalize_block(policy_observation, args.normalization),
                                   normalize_block(pooled, args.normalization)), axis=-1)
        name_suffix = f"_{args.normalization}_balanced"
        title = f"Actor input: {args.normalization}-balanced observation + graph (77D)"

    xy = TSNE(n_components=2, perplexity=100, init="pca", learning_rate="auto", random_state=0).fit_transform(features)
    np.savez_compressed(output / f"{args.prefix}{name_suffix}_tsne.npz", embedding=xy,
                        actor_input=actor_input, policy_observation=policy_observation,
                        pooled_graph=pooled, plotted_features=features,
                        normalization=args.normalization, fault_labels=labels,
                        joint_names=names, checkpoint=checkpoint)

    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    colors = plt.get_cmap("tab20", 12)
    for joint in range(12):
        mask = labels == joint
        ax.scatter(xy[mask, 0], xy[mask, 1], s=11, alpha=0.75,
                   color=colors(joint), label=str(names[joint]), rasterized=True)
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", title=title)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    for extension, options in (("pdf", {}), ("png", {"dpi": 250})):
        path = output / f"{args.prefix}{name_suffix}_tsne.{extension}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
