import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional


plt.rcParams.update({
    "font.family":    "sans-serif",
    "font.size":      11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":     120,
})


def plot_training_curves(
    histories: Dict[str, Dict],
    out_path: Optional[str] = None,
):

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    colors = plt.cm.tab10.colors

    for i, (name, h) in enumerate(histories.items()):
        c = colors[i % len(colors)]
        epochs = range(1, len(h["train_loss"]) + 1)

        axes[0].plot(epochs, h["train_loss"], color=c, linestyle="--", alpha=0.5, label=f"{name} train")
        axes[0].plot(epochs, h["val_loss"],   color=c, linestyle="-",  label=f"{name} val")

        if "train_r" in h:
            axes[1].plot(epochs, h["train_r"], color=c, linestyle="--", alpha=0.5)
        if "val_r" in h:
            axes[1].plot(epochs, h["val_r"], color=c, linestyle="-", label=f"{name} val")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training and validation loss")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Pearson r")
    axes[1].set_title("Validation Pearson correlation")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    _save_or_show(fig, out_path)
    return fig


def plot_ablation_results(
    results: List[Dict],
    metric: str = "test_pearson_r",
    out_path: Optional[str] = None,
):

    names  = [r["name"]  for r in results]
    values = [r[metric]  for r in results]

    # Sort by value
    order  = np.argsort(values)
    names  = [names[i]  for i in order]
    values = [values[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(names) + 1.5))
    bars = ax.barh(names, values, color="#4C72B0", height=0.6)

    # Annotate bars
    for bar, val in zip(bars, values):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)

    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title("Ablation study results (chr5 test set)")
    ax.set_xlim(0, max(values) * 1.15)
    plt.tight_layout()
    _save_or_show(fig, out_path)
    return fig


def plot_transfer_comparison(
    results: Dict,
    out_path: Optional[str] = None,
):
    labels = ["Transfer learning\n(frozen trunk)", "Scratch CNN"]
    values = [
        results["transfer_learning"]["pearson_r"],
        results["scratch"]["pearson_r"],
    ]

    colors = ["#4C72B0", "#DD8452"]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, values, color=colors, width=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                f"{val:.4f}", ha="center", fontsize=11, fontweight="bold")

    ax.set_ylabel("Pearson r (test set)")
    ax.set_title("Task 2: Enhancer activity prediction")
    ax.set_ylim(0, max(values) * 1.25)
    plt.tight_layout()
    _save_or_show(fig, out_path)
    return fig

def plot_coverage_example(
    pred: np.ndarray,
    target: np.ndarray,
    track_idx: int = 0,
    region_label: str = "",
    out_path: Optional[str] = None,
):
    seq_len = pred.shape[1]
    x       = np.arange(seq_len)

    fig, axes = plt.subplots(2, 1, figsize=(12, 4), sharex=True)

    axes[0].fill_between(x, target[track_idx], alpha=0.7, color="#4C72B0", linewidth=0)
    axes[0].set_ylabel("Ground truth\n(log1p coverage)")
    axes[0].set_title(f"Coverage track {track_idx}" + (f" — {region_label}" if region_label else ""))

    axes[1].fill_between(x, pred[track_idx], alpha=0.7, color="#DD8452", linewidth=0)
    axes[1].set_ylabel("Predicted\ncoverage")
    axes[1].set_xlabel("Position (bp)")

    plt.tight_layout()
    _save_or_show(fig, out_path)
    return fig

def plot_model_comparison(
    model_results: Dict[str, Dict],
    out_path: Optional[str] = None,
):
    names   = list(model_results.keys())
    r_vals  = [model_results[n]["pearson_r"] for n in names]
    mse_vals = [model_results[n]["mse"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    colors = ["#4C72B0", "#55A868"][:len(names)]

    for ax, vals, title, ylabel in zip(
        axes,
        [r_vals, mse_vals],
        ["Pearson r (chr5 test)", "MSE (chr5 test)"],
        ["Pearson r", "MSE"],
    ):
        bars = ax.bar(names, vals, color=colors, width=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.01,
                    f"{val:.4f}", ha="center", fontsize=10)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    plt.tight_layout()
    _save_or_show(fig, out_path)
    return fig

def _save_or_show(fig, out_path):
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"Saved figure: {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    print("visualize.py loaded.")
