"""Compare the 64-D side-pooled actor latent of EGAL SP and ablations A and B.

A adds the MS-PPO invariant critic; B also uses per-orbit joint encoders and
fault heads. For each model, the final latent (left and right side means of
the graph nodes, as fed to the action MLP) at complete failure is projected
with t-SNE and colored by faulted joint. The titles report 5-NN joint
accuracy and the share of front/rear confusions.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = ROOT.parent / "presentation/figs/ablations"
LATENTS = "latents/equivgcn_steps_200-200_n1_seed_0_fault_0.0.npz"
RUNS = (
    ("EGAL side-pooled", "v12_egal_deep_fault_side_pooled_tsne"),
    ("A: + MS critic", "v12_egal_sp_ms_critic_tsne"),
    ("B: + orbit encoders + MS critic", "v12_egal_sp_orbit_ms_critic_tsne"),
)


def swapped_joint(names: list[str], swap_front_rear: bool) -> np.ndarray:
    def partner(name: str) -> str:
        if swap_front_rear:
            return ("R" if name[0] == "F" else "F") + name[1:]
        return name[0] + ("R" if name[1] == "L" else "L") + name[2:]
    return np.array([names.index(partner(name)) for name in names])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    palette = plt.get_cmap("tab20").colors
    colors = [palette[i] for i in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    fig.subplots_adjust(bottom=0.2, wspace=0.05)
    for ax, (title, directory) in zip(axes, RUNS):
        data = np.load(ROOT / "logs/evaluation" / directory / LATENTS)
        nodes, labels = data["graph_nodes"][-1], data["fault_labels"][-1]
        names = [str(name) for name in data["joint_names"]]
        latent = np.concatenate((nodes[:, :7].mean(1), nodes[:, 7:].mean(1)), 1)
        assert np.allclose(latent, data["actor_input"][-1][:, 45:], atol=1e-5)
        predicted = cross_val_predict(KNeighborsClassifier(5), latent, labels, cv=5)
        accuracy = np.mean(predicted == labels)
        front_rear = np.mean(predicted == swapped_joint(names, True)[labels])
        left_right = np.mean(predicted == swapped_joint(names, False)[labels])
        print(f"{title:34s} 5-NN joint acc {accuracy:.3f}  front<->rear confusions {front_rear:.3f}  "
              f"left<->right confusions {left_right:.3f}")
        xy = TSNE(2, perplexity=50, init="pca", learning_rate="auto", random_state=0).fit_transform(latent)
        for joint in range(12):
            mask = labels == joint
            ax.scatter(xy[mask, 0], xy[mask, 1], s=10, alpha=0.7, color=colors[joint], rasterized=True)
        ax.set_title(f"{title}\n5-NN acc {accuracy:.2f}, front/rear conf. {front_rear:.2f}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[i], markeredgecolor="none",
               markersize=7, label=names[i].removesuffix("_joint").replace("_", " "))
        for i in range(12)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    for extension in ("png", "pdf"):
        path = output / f"v12_sp_ms_critic_final_latent_tsne.{extension}"
        fig.savefig(path, bbox_inches="tight", dpi=200)
        print(path)


if __name__ == "__main__":
    main()
