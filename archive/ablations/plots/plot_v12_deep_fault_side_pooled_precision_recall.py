"""Compare matched V12 deep-fault fault-detection precision and recall."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SOURCES = {
    "Deep fault EGAL": ROOT / "logs/evaluation/v12_egal_deep_fault_diagnostics/latents",
    "Deep fault + side pooled EGAL": ROOT / "logs/evaluation/v12_egal_deep_fault_side_pooled_tsne/latents",
}
OUTPUT = ROOT.parent / "presentation/figs"
ALPHAS = (0.0, 0.1, 0.9)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, directory in SOURCES.items():
        for alpha in ALPHAS:
            path = directory / f"equivgcn_steps_200-200_n1_seed_0_fault_{alpha:.1f}.npz"
            with np.load(path) as data:
                probability = data["fault_probability"][-1]
                truth = data["fault_mask"][-1].astype(bool)
                if probability.shape != truth.shape or probability.shape != (720, 12):
                    raise ValueError(f"Unexpected predictions in {path}")
                prediction = probability >= 0.5
                tp = int(np.sum(prediction & truth))
                fp = int(np.sum(prediction & ~truth))
                fn = int(np.sum(~prediction & truth))
                rows.append({
                    "model": model, "alpha": alpha, "samples": len(truth),
                    "true_positives": tp, "false_positives": fp,
                    "false_negatives": fn,
                    "precision": tp / (tp + fp) if tp + fp else float("nan"),
                    "recall": tp / (tp + fn) if tp + fn else float("nan"),
                })

    csv_path = OUTPUT / "v12_deep_fault_side_pooled_precision_recall.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    x = np.arange(len(ALPHAS))
    width = 0.35
    colors = ("tab:blue", "tab:orange")
    for ax, metric, title in zip(axes, ("precision", "recall"), ("Precision", "Recall")):
        for i, (model, color) in enumerate(zip(SOURCES, colors)):
            selected = [row for row in rows if row["model"] == model]
            values = np.array([row[metric] for row in selected]) * 100
            bars = ax.bar(x + (i - 0.5) * width, values, width,
                          color=color, label=model)
            for bar, value in zip(bars, values):
                ax.annotate(f"{value:.1f}%" if value >= 1 else f"{value:.2f}%",
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
        ax.set(title=title, xlabel="Motor-strength coefficient $\\alpha$",
               ylabel="Percent", xticks=x, xticklabels=[f"{a:.1f}" for a in ALPHAS],
               ylim=(0, 108))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), frameon=False)
    for extension, options in (("pdf", {}), ("png", {"dpi": 300})):
        path = OUTPUT / f"v12_deep_fault_side_pooled_precision_recall.{extension}"
        fig.savefig(path, bbox_inches="tight", **options)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
