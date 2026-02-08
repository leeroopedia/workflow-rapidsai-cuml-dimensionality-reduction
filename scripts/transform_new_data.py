#!/usr/bin/env python3
"""
Transform new data using a previously fitted PCA or UMAP model.

Demonstrates Step 5 of the workflow: applying a trained dimensionality
reduction model to held-out or streaming data. Note that t-SNE does
not support transform() on new points.

Usage:
    python scripts/transform_new_data.py --algorithm pca
    python scripts/transform_new_data.py --algorithm umap
    python scripts/transform_new_data.py --help
"""

import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.algorithms.pca import run_pca, transform_new_data as pca_transform, inverse_transform
from src.algorithms.umap_reducer import run_umap, transform_new_data as umap_transform
from src.data.loader import load_dataset
from src.data.preprocessing import scale_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--algorithm",
        choices=["pca", "umap"],
        default="pca",
        help="Algorithm to demonstrate (t-SNE does not support transform)",
    )
    parser.add_argument(
        "--dataset",
        default="digits",
        help="Dataset to use (default: digits)",
    )
    args = parser.parse_args()

    # Load and split data into train/test
    X, labels, name = load_dataset(args.dataset)
    X, _ = scale_features(X)

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    labels_train = labels[:split_idx] if labels is not None else None
    labels_test = labels[split_idx:] if labels is not None else None

    logger.info("Train: %s, Test: %s", X_train.shape, X_test.shape)

    if args.algorithm == "pca":
        # Fit PCA on training data
        result = run_pca(X_train, n_components=2)

        # Transform test data
        test_embedding = pca_transform(result.model, X_test)
        logger.info("PCA test embedding shape: %s", test_embedding.shape)

        # Inverse transform to reconstruct
        reconstructed = inverse_transform(result.model, test_embedding)
        reconstruction_error = np.mean((X_test - reconstructed) ** 2)
        logger.info("PCA reconstruction MSE: %.6f", reconstruction_error)

    elif args.algorithm == "umap":
        # Fit UMAP on training data
        result = run_umap(X_train, n_components=2)

        # Transform test data into learned embedding
        test_embedding = umap_transform(result.model, X_test)
        logger.info("UMAP test embedding shape: %s", test_embedding.shape)

    logger.info("Transform demonstration complete.")


if __name__ == "__main__":
    main()
