"""SHAP-based feature attribution + connectome visualization helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class EdgeRanking:
    edge_index: int
    region_i: int
    region_j: int
    region_i_name: str
    region_j_name: str
    mean_abs_shap: float
    mean_value_sz: float
    mean_value_hc: float


def rank_edges_by_shap(
    mean_abs_shap: np.ndarray,
    region_labels: list[str],
) -> pd.DataFrame:
    n = len(region_labels)
    iu, ju = np.triu_indices(n, k=1)
    df = pd.DataFrame({
        "edge_index": np.arange(len(mean_abs_shap)),
        "region_i": iu,
        "region_j": ju,
        "region_i_name": [region_labels[i] for i in iu],
        "region_j_name": [region_labels[j] for j in ju],
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return df


def top_edge_matrix(df_ranked: pd.DataFrame, n_regions: int, top_k: int = 20, values: np.ndarray | None = None) -> np.ndarray:
    """Build symmetric (n_regions x n_regions) matrix with top-k edges populated.

    If `values` is provided (length = n_edges in original order), use those values;
    otherwise use mean_abs_shap.
    """
    M = np.zeros((n_regions, n_regions))
    top = df_ranked.head(top_k)
    for _, row in top.iterrows():
        if values is not None:
            v = float(values[int(row["edge_index"])])
        else:
            v = float(row["mean_abs_shap"])
        i, j = int(row["region_i"]), int(row["region_j"])
        M[i, j] = v
        M[j, i] = v
    return M


def plot_top_connectome(
    top_matrix: np.ndarray,
    region_coords: np.ndarray,
    title: str = "Top discriminating FC edges",
    edge_threshold: str = "0%",
    save_path: str | None = None,
):
    from nilearn import plotting
    display = plotting.plot_connectome(
        adjacency_matrix=top_matrix,
        node_coords=region_coords,
        edge_threshold=edge_threshold,
        node_size=30,
        title=title,
        colorbar=True,
        display_mode="lzry",
    )
    if save_path:
        display.savefig(save_path, dpi=150)
    return display


def plot_top_edges_bar(df_ranked: pd.DataFrame, top_k: int = 20, save_path: str | None = None):
    import matplotlib.pyplot as plt
    top = df_ranked.head(top_k).iloc[::-1]
    labels = [f"{r.region_i_name[:18]} -- {r.region_j_name[:18]}" for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.3 * top_k)))
    ax.barh(labels, top["mean_abs_shap"].values, color="steelblue")
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"Top {top_k} discriminating FC edges")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
