"""
GPU-accelerated PCA (Principal Component Analysis).

PCA performs linear dimensionality reduction by projecting data onto the
directions of maximum variance. cuML's PCA uses GPU-accelerated SVD
(full or Jacobi solver) for fast eigendecomposition.

Key properties:
- Deterministic results
- Supports transform() and inverse_transform() for new data
- Provides explained_variance_ratio_ for selecting n_components
- Best for linear relationships and when reconstruction is needed
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PCAResult:
    """Container for PCA results."""

    embedding: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_variance: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray
    n_components: int
    fit_time_seconds: float
    algorithm: str = "pca"
    model: Any = field(default=None, repr=False)


def run_pca(
    X: np.ndarray,
    n_components: int = 2,
    svd_solver: str = "auto",
    whiten: bool = False,
    tol: float = 1e-7,
) -> PCAResult:
    """Run PCA dimensionality reduction on GPU.

    Args:
        X: Input data of shape (n_samples, n_features), float32.
        n_components: Number of components to retain.
        svd_solver: SVD solver - "auto", "full", or "jacobi".
        whiten: Whether to whiten the output (unit component variance).
        tol: Convergence tolerance for Jacobi solver.

    Returns:
        PCAResult with embedding, variance info, and fitted model.
    """
    try:
        return _run_pca_gpu(X, n_components, svd_solver, whiten, tol)
    except ImportError:
        logger.warning("cuML not available, falling back to sklearn PCA")
        return _run_pca_cpu(X, n_components, svd_solver, whiten)


def _run_pca_gpu(
    X: np.ndarray,
    n_components: int,
    svd_solver: str,
    whiten: bool,
    tol: float,
) -> PCAResult:
    """Run PCA using cuML GPU acceleration."""
    import cupy as cp
    from cuml.decomposition import PCA

    logger.info(
        "Fitting GPU PCA: n_components=%d, svd_solver=%s, data shape=%s",
        n_components,
        svd_solver,
        X.shape,
    )

    model = PCA(
        n_components=n_components,
        svd_solver=svd_solver,
        whiten=whiten,
        tol=tol,
        output_type="numpy",
    )

    start = time.perf_counter()
    embedding = model.fit_transform(cp.asarray(X, dtype=cp.float32))
    fit_time = time.perf_counter() - start

    evr = np.asarray(model.explained_variance_ratio_)
    cumvar = np.cumsum(evr)

    logger.info(
        "PCA complete in %.3fs — explained variance: %.1f%% (top %d components)",
        fit_time,
        cumvar[-1] * 100,
        n_components,
    )

    return PCAResult(
        embedding=np.asarray(embedding),
        explained_variance_ratio=evr,
        cumulative_variance=cumvar,
        components=np.asarray(model.components_),
        singular_values=np.asarray(model.singular_values_),
        n_components=n_components,
        fit_time_seconds=fit_time,
        model=model,
    )


def _run_pca_cpu(
    X: np.ndarray,
    n_components: int,
    svd_solver: str,
    whiten: bool,
) -> PCAResult:
    """CPU fallback using sklearn."""
    from sklearn.decomposition import PCA

    model = PCA(n_components=n_components, svd_solver=svd_solver, whiten=whiten)

    start = time.perf_counter()
    embedding = model.fit_transform(X)
    fit_time = time.perf_counter() - start

    evr = model.explained_variance_ratio_
    cumvar = np.cumsum(evr)

    logger.info(
        "PCA (CPU) complete in %.3fs — explained variance: %.1f%%",
        fit_time,
        cumvar[-1] * 100,
    )

    return PCAResult(
        embedding=embedding,
        explained_variance_ratio=evr,
        cumulative_variance=cumvar,
        components=model.components_,
        singular_values=model.singular_values_,
        n_components=n_components,
        fit_time_seconds=fit_time,
        model=model,
    )


def transform_new_data(model: Any, X_new: np.ndarray) -> np.ndarray:
    """Transform new data using a fitted PCA model.

    Args:
        model: Fitted PCA model (cuML or sklearn).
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


def inverse_transform(model: Any, X_reduced: np.ndarray) -> np.ndarray:
    """Reconstruct data from the reduced representation.

    Args:
        model: Fitted PCA model (cuML or sklearn).
        X_reduced: Reduced data of shape (n_samples, n_components).

    Returns:
        Reconstructed data of shape (n_samples, n_features).
    """
    try:
        import cupy as cp

        result = model.inverse_transform(cp.asarray(X_reduced, dtype=cp.float32))
        return np.asarray(result)
    except (ImportError, TypeError):
        return model.inverse_transform(X_reduced)
