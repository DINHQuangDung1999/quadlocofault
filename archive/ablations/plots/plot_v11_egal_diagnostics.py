"""Plot v11 EGAL latent t-SNE and flat recovery traces from eval.py NPZ files."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


def main() -> None:
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    latent_paths = sorted((output / "latents").glob("equivgcn_*.npz"))
    trace_paths = sorted((output / "timeseries").glob("equivgcn_*.npz"))
    if not latent_paths or not trace_paths:
        raise FileNotFoundError("Expected both an EquivGCN latent NPZ and timeseries NPZ")
    output.mkdir(parents=True, exist_ok=True)

    with np.load(latent_paths[-1]) as data:
        latent = data["fused_latent"][-1]
        labels = data["fault_labels"][-1]
        names = data["joint_names"]
        checkpoint = str(data["checkpoint"])
    if "/v11/" not in checkpoint:
        raise ValueError(f"Latent data is not from a v11 checkpoint: {checkpoint}")
    if len(np.unique(labels)) != 12:
        raise ValueError("Expected examples from all 12 faulty joints")
    embedding = TSNE(n_components=2, perplexity=100, init="pca", learning_rate="auto", random_state=0).fit_transform(latent)
    np.savez_compressed(output / "v11_egal_tsne.npz", embedding=embedding, latent=latent, fault_labels=labels, joint_names=names, checkpoint=checkpoint)
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.get_cmap("tab20", 12)
    for joint in range(12):
        mask = labels == joint
        ax.scatter(embedding[mask, 0], embedding[mask, 1], s=12, alpha=.75, color=colors(joint), label=f"{names[joint]} ({mask.sum()})", rasterized=True)
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "v11_egal_tsne.pdf", bbox_inches="tight")
    fig.savefig(output / "v11_egal_tsne.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    with np.load(trace_paths[-1]) as data:
        time = data["time_s"]
        command = data["command_xy_mps"][:, 0]
        measured_x = data["measured_xy_mps"][:, 0]
        measured_y = data["measured_xy_mps"][:, 1]
        probability = data["fault_probability"]
        joint_names = data["joint_names"]
        fault_joint = str(data["fault_joint"])
        fault_time = float(data["fault_time_s"])
        trace_checkpoint = str(data["checkpoint"])
    if trace_checkpoint != checkpoint:
        raise ValueError("Latent and trace data use different checkpoints")
    # The final sample can contain the simulator's episode reset velocity.
    if len(time) > 1 and measured_x[-1] < 0.1 and measured_x[-2] > 0.5:
        time = time[:-1]
        command = command[:-1]
        measured_x = measured_x[:-1]
        measured_y = measured_y[:-1]
        probability = probability[:-1]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(time, command, label="commanded $v_x$", color="black", ls="--")
    axes[0].plot(time, measured_x, label="measured $v_x$", color="tab:blue")
    axes[0].plot(time, measured_y, label="measured $v_y$", color="tab:orange")
    axes[0].set(ylabel="Forward velocity (m/s)")
    axes[0].legend()
    fault_index = list(joint_names).index(fault_joint)
    axes[1].plot(time, probability[:, fault_index], label=fault_joint, color="tab:red", lw=2)
    axes[1].plot(time, np.nanmax(np.delete(probability, fault_index, axis=1), axis=1), label="highest other joint", color="tab:gray", alpha=.8)
    axes[1].set(xlabel="Time (s)", ylabel="Predicted fault probability", ylim=(-.03, 1.03))
    axes[1].legend()
    for ax in axes:
        ax.axvline(fault_time, color="tab:red", ls=":", label="fault applied")
        ax.grid(alpha=.2)
    # fig.suptitle(f"v11 EGAL: {fault_joint}, complete failure")
    fig.tight_layout()
    fig.savefig(output / "v11_egal_velocity_fault_probability.pdf", bbox_inches="tight")
    fig.savefig(output / "v11_egal_velocity_fault_probability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
