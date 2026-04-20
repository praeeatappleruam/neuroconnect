"""Metric aggregation and plotting helpers."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def results_table(cv_results: Iterable) -> pd.DataFrame:
    rows = [r.aggregate() for r in cv_results]
    df = pd.DataFrame(rows).set_index("model")
    return df


def pretty_table(df: pd.DataFrame) -> pd.DataFrame:
    """Format mean +/- std into single-column strings for each metric."""
    metrics = ["accuracy", "roc_auc", "precision", "recall", "f1"]
    out = pd.DataFrame(index=df.index)
    for m in metrics:
        mean = df[f"{m}_mean"]
        std = df[f"{m}_std"]
        out[m] = [f"{mu:.3f} \u00b1 {sd:.3f}" for mu, sd in zip(mean, std)]
    return out


def plot_model_comparison(df: pd.DataFrame, save_path: str | None = None):
    import matplotlib.pyplot as plt
    metrics = ["accuracy", "roc_auc", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df.index))
    width = 0.15
    for i, m in enumerate(metrics):
        ax.bar(
            x + i * width,
            df[f"{m}_mean"],
            width,
            yerr=df[f"{m}_std"],
            capsize=3,
            label=m,
        )
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(df.index, rotation=20, ha="right")
    ax.set_ylabel("score (mean \u00b1 std across 5 folds)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on COBRE (5-fold stratified CV)")
    ax.legend(loc="lower right", ncol=5, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion(cm: np.ndarray, labels=("HC", "SZ"), title: str = "", save_path: str | None = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def summed_confusion(cv_result) -> np.ndarray:
    return np.sum([f.cm for f in cv_result.folds], axis=0)
