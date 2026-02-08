#!/usr/bin/env python3
"""
GPU-accelerated dimensionality reduction using cuML.

Runs PCA, UMAP, and/or t-SNE on the specified dataset, generates
2D embeddings, and optionally produces visualization plots.

Usage:
    python scripts/run_reduction.py
    python scripts/run_reduction.py --algorithm umap --dataset digits
    python scripts/run_reduction.py --config config/default.yaml --no-plot
    python scripts/run_reduction.py --help
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.algorithms.pca import run_pca
from src.algorithms.tsne import run_tsne
from src.algorithms.umap_reducer import run_umap
from src.data.loader import load_dataset
from src.data.preprocessing import scale_features
from src.utils.config import build_argument_parser, load_config
from src.utils.visualization import plot_embeddings, plot_pca_variance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = load_config(args)

    # Step 1: Data Preparation
    logger.info("=" * 60)
    logger.info("Step 1: Data Preparation")
    logger.info("=" * 60)

    data_cfg = config["data"]
    X, labels, dataset_name = load_dataset(
        source=data_cfg["source"],
        n_samples=data_cfg.get("n_samples", 1500),
        random_state=data_cfg.get("random_state", 42),
    )
    logger.info("Dataset: %s — shape: %s", dataset_name, X.shape)

    if data_cfg.get("scale", True):
        X, _ = scale_features(X)
        logger.info("Applied feature scaling")

    # Step 2-4: Algorithm Selection, Fitting, Embedding Extraction
    algorithm = config.get("algorithm", "all")
    run_all = algorithm == "all"
    plot_results = []

    if run_all or algorithm == "pca":
        logger.info("=" * 60)
        logger.info("Step 2-4: PCA")
        logger.info("=" * 60)

        pca_cfg = config.get("pca", {})
        pca_result = run_pca(
            X,
            n_components=pca_cfg.get("n_components", 2),
            svd_solver=pca_cfg.get("svd_solver", "auto"),
            whiten=pca_cfg.get("whiten", False),
            tol=pca_cfg.get("tol", 1e-7),
        )

        var_pct = pca_result.cumulative_variance[-1] * 100
        logger.info(
            "PCA: %d components capture %.1f%% variance (%.3fs)",
            pca_result.n_components,
            var_pct,
            pca_result.fit_time_seconds,
        )

        plot_results.append({
            "name": "PCA",
            "embedding": pca_result.embedding,
            "subtitle": f"Explained variance: {var_pct:.1f}% | {pca_result.fit_time_seconds:.3f}s",
        })

    if run_all or algorithm == "umap":
        logger.info("=" * 60)
        logger.info("Step 2-4: UMAP")
        logger.info("=" * 60)

        umap_cfg = config.get("umap", {})
        umap_result = run_umap(
            X,
            n_components=umap_cfg.get("n_components", 2),
            n_neighbors=umap_cfg.get("n_neighbors", 15),
            min_dist=umap_cfg.get("min_dist", 0.1),
            spread=umap_cfg.get("spread", 1.0),
            metric=umap_cfg.get("metric", "euclidean"),
            n_epochs=umap_cfg.get("n_epochs"),
            learning_rate=umap_cfg.get("learning_rate", 1.0),
            init=umap_cfg.get("init", "spectral"),
            build_algo=umap_cfg.get("build_algo", "auto"),
            random_state=umap_cfg.get("random_state", 42),
        )

        logger.info(
            "UMAP: n_neighbors=%d, min_dist=%.2f (%.3fs)",
            umap_result.n_neighbors,
            umap_result.min_dist,
            umap_result.fit_time_seconds,
        )

        plot_results.append({
            "name": "UMAP",
            "embedding": umap_result.embedding,
            "subtitle": f"n_neighbors={umap_result.n_neighbors} | {umap_result.fit_time_seconds:.3f}s",
        })

    if run_all or algorithm == "tsne":
        logger.info("=" * 60)
        logger.info("Step 2-4: t-SNE")
        logger.info("=" * 60)

        tsne_cfg = config.get("tsne", {})
        tsne_result = run_tsne(
            X,
            perplexity=tsne_cfg.get("perplexity", 30.0),
            early_exaggeration=tsne_cfg.get("early_exaggeration", 12.0),
            learning_rate=tsne_cfg.get("learning_rate", 200.0),
            max_iter=tsne_cfg.get("max_iter", 1000),
            method=tsne_cfg.get("method", "fft"),
            metric=tsne_cfg.get("metric", "euclidean"),
            random_state=tsne_cfg.get("random_state", 42),
        )

        logger.info(
            "t-SNE: KL divergence=%.4f, iterations=%d (%.3fs)",
            tsne_result.kl_divergence,
            tsne_result.n_iter,
            tsne_result.fit_time_seconds,
        )

        plot_results.append({
            "name": "t-SNE",
            "embedding": tsne_result.embedding,
            "subtitle": f"KL={tsne_result.kl_divergence:.4f} | {tsne_result.fit_time_seconds:.3f}s",
        })

    # Step 5: Visualization
    vis_cfg = config.get("visualization", {})
    if vis_cfg.get("enabled", True) and plot_results:
        logger.info("=" * 60)
        logger.info("Step 5: Visualization")
        logger.info("=" * 60)

        output_dir = vis_cfg.get("output_dir", "outputs")
        plot_embeddings(
            results=plot_results,
            labels=labels,
            dataset_name=dataset_name,
            output_dir=output_dir,
            figsize=tuple(vis_cfg.get("figsize", [14, 5])),
            point_size=vis_cfg.get("point_size", 5),
            alpha=vis_cfg.get("alpha", 0.7),
            colormap=vis_cfg.get("colormap", "Spectral"),
        )

        # PCA variance plot
        if (run_all or algorithm == "pca") and "pca_result" in dir():
            plot_pca_variance(
                pca_result.explained_variance_ratio,
                dataset_name=dataset_name,
                output_dir=output_dir,
            )

    logger.info("=" * 60)
    logger.info("Done!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
