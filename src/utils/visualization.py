"""
Visualization utilities for dimensionality reduction results.

Generates scatter plots of 2D embeddings colored by cluster labels or
continuous values (e.g., swiss roll position).
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def plot_embeddings(
    results: List[dict],
    labels: Optional[np.ndarray] = None,
    dataset_name: str = "dataset",
    output_dir: str = "outputs",
    figsize: Tuple[int, int] = (14, 5),
    point_size: int = 5,
    alpha: float = 0.7,
    colormap: str = "Spectral",
) -> Optional[str]:
    """Plot 2D embeddings from one or more algorithms side by side.

    Args:
        results: List of dicts with keys "name", "embedding", and optionally
                 "subtitle" for extra info below the algorithm name.
        labels: Optional class labels or continuous values for coloring points.
        dataset_name: Name of the dataset (used in title and filename).
        output_dir: Directory to save the plot.
        figsize: Figure size as (width, height).
        point_size: Scatter point size.
        alpha: Point transparency.
        colormap: Matplotlib colormap name.

    Returns:
        Path to saved figure, or None if visualization fails.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping visualization")
        return None

    n_plots = len(results)
    if n_plots == 0:
        return None

    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    for ax, result in zip(axes, results):
        embedding = result["embedding"]
        name = result["name"]
        subtitle = result.get("subtitle", "")

        scatter = ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=labels if labels is not None else None,
            cmap=colormap if labels is not None else None,
            s=point_size,
            alpha=alpha,
            edgecolors="none",
        )

        title = name.upper()
        if subtitle:
            title += f"\n{subtitle}"
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.tick_params(labelsize=8)

    if labels is not None and n_plots > 0:
        plt.colorbar(scatter, ax=axes[-1], shrink=0.8, label="Label")

    fig.suptitle(
        f"Dimensionality Reduction — {dataset_name}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    filename = f"embedding_{dataset_name}.png"
    filepath = os.path.join(output_dir, filename)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved embedding plot to %s", filepath)
    return filepath


def plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    dataset_name: str = "dataset",
    output_dir: str = "outputs",
) -> Optional[str]:
    """Plot PCA explained variance ratio (scree plot).

    Args:
        explained_variance_ratio: Array of variance ratios per component.
        dataset_name: Name of the dataset for the title.
        output_dir: Directory to save the plot.

    Returns:
        Path to saved figure, or None if visualization fails.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping variance plot")
        return None

    cumulative = np.cumsum(explained_variance_ratio)
    n = len(explained_variance_ratio)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(1, n + 1), explained_variance_ratio, alpha=0.7, label="Individual")
    ax.step(range(1, n + 1), cumulative, where="mid", color="red", label="Cumulative")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title(f"PCA Explained Variance — {dataset_name}")
    ax.legend()
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(0, 1.05)

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"pca_variance_{dataset_name}.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved PCA variance plot to %s", filepath)
    return filepath
