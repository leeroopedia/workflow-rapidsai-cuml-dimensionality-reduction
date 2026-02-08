"""
GPU-accelerated t-SNE (t-distributed Stochastic Neighbor Embedding).

t-SNE creates high-quality 2D visualizations by converting pairwise
similarities to probability distributions and minimizing KL divergence
between the high- and low-dimensional representations.

Key properties:
- Produces excellent 2D visualizations emphasizing local neighborhoods
- Only supports n_components=2
- Does NOT support transform() — each embedding requires a full refit
- Stochastic: use random_state for reproducibility
- Three methods: "fft" (fastest), "barnes_hut" (classic), "exact" (accurate)
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TSNEResult:
    """Container for t-SNE results."""

    embedding: np.ndarray
    kl_divergence: float
    n_iter: int
    perplexity: float
    fit_time_seconds: float
    algorithm: str = "tsne"
    model: Any = field(default=None, repr=False)


def run_tsne(
    X: np.ndarray,
    n_components: int = 2,
    perplexity: float = 30.0,
    early_exaggeration: float = 12.0,
    learning_rate: float = 200.0,
    max_iter: int = 1000,
    method: str = "fft",
    metric: str = "euclidean",
    random_state: Optional[int] = 42,
) -> TSNEResult:
    """Run t-SNE dimensionality reduction on GPU.

    Args:
        X: Input data of shape (n_samples, n_features), float32.
        n_components: Output dimensionality (must be 2 for cuML t-SNE).
        perplexity: Balance between local and global structure.
            Typically between 5 and 50. Larger values consider more neighbors.
        early_exaggeration: Controls tightness of clusters in early optimization.
        learning_rate: SGD learning rate. Typically 10-1000.
        max_iter: Maximum number of optimization iterations.
        method: Approximation method:
            "fft" — fastest, uses FFT-based interpolation
            "barnes_hut" — classic Barnes-Hut approximation
            "exact" — exact computation (slow for large datasets)
        metric: Distance metric for pairwise distances.
        random_state: Random seed for reproducibility.

    Returns:
        TSNEResult with embedding, KL divergence, and model metadata.
    """
    if n_components != 2:
        logger.warning("cuML t-SNE only supports n_components=2, overriding to 2")
        n_components = 2

    try:
        return _run_tsne_gpu(
            X, n_components, perplexity, early_exaggeration,
            learning_rate, max_iter, method, metric, random_state,
        )
    except ImportError:
        logger.warning("cuML not available, falling back to sklearn t-SNE")
        return _run_tsne_cpu(
            X, n_components, perplexity, early_exaggeration,
            learning_rate, max_iter, method, metric, random_state,
        )


def _run_tsne_gpu(
    X: np.ndarray,
    n_components: int,
    perplexity: float,
    early_exaggeration: float,
    learning_rate: float,
    max_iter: int,
    method: str,
    metric: str,
    random_state: Optional[int],
) -> TSNEResult:
    """Run t-SNE using cuML GPU acceleration."""
    import cupy as cp
    from cuml.manifold import TSNE

    logger.info(
        "Fitting GPU t-SNE: perplexity=%.1f, method=%s, max_iter=%d, data shape=%s",
        perplexity,
        method,
        max_iter,
        X.shape,
    )

    model = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        early_exaggeration=early_exaggeration,
        learning_rate=learning_rate,
        max_iter=max_iter,
        method=method,
        metric=metric,
        random_state=random_state,
        output_type="numpy",
    )

    start = time.perf_counter()
    embedding = model.fit_transform(cp.asarray(X, dtype=cp.float32))
    fit_time = time.perf_counter() - start

    kl_div = float(model.kl_divergence_) if hasattr(model, "kl_divergence_") else 0.0
    n_iter = int(model.n_iter_) if hasattr(model, "n_iter_") else max_iter

    logger.info(
        "t-SNE complete in %.3fs — KL divergence: %.4f, iterations: %d",
        fit_time,
        kl_div,
        n_iter,
    )

    return TSNEResult(
        embedding=np.asarray(embedding),
        kl_divergence=kl_div,
        n_iter=n_iter,
        perplexity=perplexity,
        fit_time_seconds=fit_time,
        model=model,
    )


def _run_tsne_cpu(
    X: np.ndarray,
    n_components: int,
    perplexity: float,
    early_exaggeration: float,
    learning_rate: float,
    max_iter: int,
    method: str,
    metric: str,
    random_state: Optional[int],
) -> TSNEResult:
    """CPU fallback using sklearn."""
    from sklearn.manifold import TSNE

    # sklearn uses 'barnes_hut' or 'exact', not 'fft'
    sklearn_method = "barnes_hut" if method == "fft" else method

    model = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        early_exaggeration=early_exaggeration,
        learning_rate=learning_rate,
        max_iter=max_iter,
        method=sklearn_method,
        metric=metric,
        random_state=random_state,
    )

    start = time.perf_counter()
    embedding = model.fit_transform(X)
    fit_time = time.perf_counter() - start

    logger.info(
        "t-SNE (CPU) complete in %.3fs — KL divergence: %.4f",
        fit_time,
        model.kl_divergence_,
    )

    return TSNEResult(
        embedding=embedding,
        kl_divergence=float(model.kl_divergence_),
        n_iter=model.n_iter_,
        perplexity=perplexity,
        fit_time_seconds=fit_time,
        model=model,
    )
