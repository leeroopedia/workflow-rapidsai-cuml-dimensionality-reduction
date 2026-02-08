"""
GPU-accelerated UMAP (Uniform Manifold Approximation and Projection).

UMAP performs non-linear dimensionality reduction by constructing a fuzzy
topological representation of the high-dimensional data and then optimizing
a low-dimensional layout that preserves the topological structure.

Key properties:
- Preserves both local and global structure
- Supports transform() for projecting new data
- Supports semi-supervised mode via target labels (y parameter)
- Controllable via n_neighbors (local detail) and min_dist (embedding spread)
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class UMAPResult:
    """Container for UMAP results."""

    embedding: np.ndarray
    n_components: int
    n_neighbors: int
    min_dist: float
    fit_time_seconds: float
    algorithm: str = "umap"
    model: Any = field(default=None, repr=False)


def run_umap(
    X: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    spread: float = 1.0,
    metric: str = "euclidean",
    n_epochs: Optional[int] = None,
    learning_rate: float = 1.0,
    init: str = "spectral",
    build_algo: str = "auto",
    random_state: Optional[int] = 42,
    y: Optional[np.ndarray] = None,
) -> UMAPResult:
    """Run UMAP dimensionality reduction on GPU.

    Args:
        X: Input data of shape (n_samples, n_features), float32.
        n_components: Dimensionality of the output embedding.
        n_neighbors: Number of neighbors for graph construction.
            Smaller values focus on local structure; larger values
            capture more global structure.
        min_dist: Minimum distance between embedded points.
            Smaller values pack points tighter; larger values spread them out.
        spread: Effective scale of embedded points.
        metric: Distance metric ("euclidean", "cosine", "manhattan", etc.).
        n_epochs: Training epochs. None = auto (200 for large, 500 for small).
        learning_rate: Learning rate for the SGD optimizer.
        init: Initialization method ("spectral" or "random").
        build_algo: KNN graph algorithm ("auto", "brute_force_knn", "nn_descent").
        random_state: Random seed for reproducibility.
        y: Optional target labels for semi-supervised embedding.

    Returns:
        UMAPResult with embedding and fitted model.
    """
    try:
        return _run_umap_gpu(
            X, n_components, n_neighbors, min_dist, spread, metric,
            n_epochs, learning_rate, init, build_algo, random_state, y,
        )
    except ImportError:
        logger.warning("cuML not available, falling back to umap-learn")
        return _run_umap_cpu(
            X, n_components, n_neighbors, min_dist, spread, metric,
            n_epochs, learning_rate, init, random_state, y,
        )


def _run_umap_gpu(
    X: np.ndarray,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
    spread: float,
    metric: str,
    n_epochs: Optional[int],
    learning_rate: float,
    init: str,
    build_algo: str,
    random_state: Optional[int],
    y: Optional[np.ndarray],
) -> UMAPResult:
    """Run UMAP using cuML GPU acceleration."""
    import cupy as cp
    from cuml.manifold import UMAP

    logger.info(
        "Fitting GPU UMAP: n_components=%d, n_neighbors=%d, min_dist=%.2f, data shape=%s",
        n_components,
        n_neighbors,
        min_dist,
        X.shape,
    )

    model = UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=spread,
        metric=metric,
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        init=init,
        build_algo=build_algo,
        random_state=random_state,
        output_type="numpy",
    )

    X_gpu = cp.asarray(X, dtype=cp.float32)
    y_gpu = cp.asarray(y) if y is not None else None

    start = time.perf_counter()
    embedding = model.fit_transform(X_gpu, y=y_gpu)
    fit_time = time.perf_counter() - start

    logger.info("UMAP complete in %.3fs — embedding shape: %s", fit_time, embedding.shape)

    return UMAPResult(
        embedding=np.asarray(embedding),
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        fit_time_seconds=fit_time,
        model=model,
    )


def _run_umap_cpu(
    X: np.ndarray,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
    spread: float,
    metric: str,
    n_epochs: Optional[int],
    learning_rate: float,
    init: str,
    random_state: Optional[int],
    y: Optional[np.ndarray],
) -> UMAPResult:
    """CPU fallback using umap-learn."""
    import umap

    model = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=spread,
        metric=metric,
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        init=init,
        random_state=random_state,
    )

    start = time.perf_counter()
    embedding = model.fit_transform(X, y=y)
    fit_time = time.perf_counter() - start

    logger.info("UMAP (CPU) complete in %.3fs", fit_time)

    return UMAPResult(
        embedding=embedding,
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        fit_time_seconds=fit_time,
        model=model,
    )


def transform_new_data(model: Any, X_new: np.ndarray) -> np.ndarray:
    """Transform new data into the learned UMAP embedding space.

    Args:
        model: Fitted UMAP model (cuML or umap-learn).
        X_new: New data of shape (n_samples, n_features).

    Returns:
        Transformed data of shape (n_samples, n_components).
    """
    try:
        import cupy as cp

        result = model.transform(cp.asarray(X_new, dtype=cp.float32))
        return np.asarray(result)
    except (ImportError, TypeError):
        return model.transform(X_new)
