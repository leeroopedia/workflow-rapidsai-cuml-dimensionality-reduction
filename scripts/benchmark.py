#!/usr/bin/env python3
"""
Benchmark GPU vs CPU dimensionality reduction performance.

Runs each algorithm on datasets of increasing size and reports
execution times for both GPU (cuML) and CPU (sklearn) backends.

Usage:
    python scripts/benchmark.py
    python scripts/benchmark.py --algorithm pca --max-samples 50000
    python scripts/benchmark.py --help
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def benchmark_pca(X: np.ndarray, n_components: int = 2) -> dict:
    """Benchmark PCA on GPU and CPU."""
    results = {"algorithm": "PCA", "n_samples": X.shape[0], "n_features": X.shape[1]}

    # GPU timing
    try:
        import cupy as cp
        from cuml.decomposition import PCA as cuPCA

        model = cuPCA(n_components=n_components, output_type="numpy")
        X_gpu = cp.asarray(X, dtype=cp.float32)

        # Warmup
        model.fit_transform(X_gpu)

        start = time.perf_counter()
        model.fit_transform(X_gpu)
        results["gpu_seconds"] = time.perf_counter() - start
    except ImportError:
        results["gpu_seconds"] = None

    # CPU timing
    from sklearn.decomposition import PCA as skPCA

    model = skPCA(n_components=n_components)
    start = time.perf_counter()
    model.fit_transform(X)
    results["cpu_seconds"] = time.perf_counter() - start

    if results["gpu_seconds"] is not None:
        results["speedup"] = results["cpu_seconds"] / results["gpu_seconds"]
    else:
        results["speedup"] = None

    return results


def benchmark_umap(X: np.ndarray, n_components: int = 2) -> dict:
    """Benchmark UMAP on GPU and CPU."""
    results = {"algorithm": "UMAP", "n_samples": X.shape[0], "n_features": X.shape[1]}

    # GPU timing
    try:
        import cupy as cp
        from cuml.manifold import UMAP as cuUMAP

        model = cuUMAP(n_components=n_components, random_state=42, output_type="numpy")
        X_gpu = cp.asarray(X, dtype=cp.float32)

        start = time.perf_counter()
        model.fit_transform(X_gpu)
        results["gpu_seconds"] = time.perf_counter() - start
    except ImportError:
        results["gpu_seconds"] = None

    # CPU timing
    try:
        import umap

        model = umap.UMAP(n_components=n_components, random_state=42)
        start = time.perf_counter()
        model.fit_transform(X)
        results["cpu_seconds"] = time.perf_counter() - start
    except ImportError:
        results["cpu_seconds"] = None

    if results.get("gpu_seconds") and results.get("cpu_seconds"):
        results["speedup"] = results["cpu_seconds"] / results["gpu_seconds"]
    else:
        results["speedup"] = None

    return results


def benchmark_tsne(X: np.ndarray) -> dict:
    """Benchmark t-SNE on GPU and CPU."""
    results = {"algorithm": "t-SNE", "n_samples": X.shape[0], "n_features": X.shape[1]}

    # GPU timing
    try:
        import cupy as cp
        from cuml.manifold import TSNE as cuTSNE

        model = cuTSNE(random_state=42, output_type="numpy")
        X_gpu = cp.asarray(X, dtype=cp.float32)

        start = time.perf_counter()
        model.fit_transform(X_gpu)
        results["gpu_seconds"] = time.perf_counter() - start
    except ImportError:
        results["gpu_seconds"] = None

    # CPU timing
    from sklearn.manifold import TSNE as skTSNE

    model = skTSNE(random_state=42)
    start = time.perf_counter()
    model.fit_transform(X)
    results["cpu_seconds"] = time.perf_counter() - start

    if results["gpu_seconds"] is not None:
        results["speedup"] = results["cpu_seconds"] / results["gpu_seconds"]
    else:
        results["speedup"] = None

    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--algorithm",
        choices=["pca", "umap", "tsne", "all"],
        default="all",
        help="Algorithm to benchmark",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=10000,
        help="Maximum number of samples to test",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=50,
        help="Number of features in synthetic data",
    )
    args = parser.parse_args()

    sample_sizes = [1000, 5000, 10000]
    sample_sizes = [s for s in sample_sizes if s <= args.max_samples]

    logger.info("Benchmarking dimensionality reduction: GPU vs CPU")
    logger.info("Sample sizes: %s, Features: %d", sample_sizes, args.n_features)

    all_results = []

    for n_samples in sample_sizes:
        rng = np.random.default_rng(42)
        X = rng.standard_normal((n_samples, args.n_features)).astype(np.float32)

        if args.algorithm in ("pca", "all"):
            r = benchmark_pca(X)
            all_results.append(r)
            _print_result(r)

        if args.algorithm in ("umap", "all"):
            r = benchmark_umap(X)
            all_results.append(r)
            _print_result(r)

        if args.algorithm in ("tsne", "all") and n_samples <= 5000:
            r = benchmark_tsne(X)
            all_results.append(r)
            _print_result(r)

    logger.info("Benchmark complete.")


def _print_result(r: dict) -> None:
    gpu = f"{r['gpu_seconds']:.3f}s" if r.get("gpu_seconds") else "N/A"
    cpu = f"{r['cpu_seconds']:.3f}s" if r.get("cpu_seconds") else "N/A"
    speedup = f"{r['speedup']:.1f}x" if r.get("speedup") else "N/A"
    logger.info(
        "%-6s | n=%6d, d=%3d | GPU: %8s | CPU: %8s | Speedup: %s",
        r["algorithm"],
        r["n_samples"],
        r["n_features"],
        gpu,
        cpu,
        speedup,
    )


if __name__ == "__main__":
    main()
