"""
Configuration loading and CLI argument parsing.

Supports YAML config files with command-line overrides.
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "default.yaml"


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Load configuration from YAML file and apply CLI overrides.

    Args:
        args: Parsed command-line arguments. Must include 'config' path.

    Returns:
        Merged configuration dictionary.
    """
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides
    if hasattr(args, "algorithm") and args.algorithm is not None:
        config["algorithm"] = args.algorithm
    if hasattr(args, "dataset") and args.dataset is not None:
        config["data"]["source"] = args.dataset
    if hasattr(args, "n_components") and args.n_components is not None:
        for algo in ("pca", "umap", "tsne"):
            if algo in config:
                config[algo]["n_components"] = args.n_components
    if hasattr(args, "no_plot") and args.no_plot:
        config["visualization"]["enabled"] = False
    if hasattr(args, "output_dir") and args.output_dir is not None:
        config["visualization"]["output_dir"] = args.output_dir

    logger.debug("Loaded config from %s", config_path)
    return config


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the reduction scripts.

    Returns:
        Configured argparse.ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="GPU-accelerated dimensionality reduction using cuML",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  # Run all algorithms on the digits dataset
  python scripts/run_reduction.py

  # Run only UMAP on a custom CSV file
  python scripts/run_reduction.py --algorithm umap --dataset data/features.csv

  # Run PCA with 10 components and no visualization
  python scripts/run_reduction.py --algorithm pca --n-components 10 --no-plot
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["pca", "umap", "tsne", "all"],
        default=None,
        help="Algorithm to run (overrides config)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset source: 'digits', 'iris', 'blobs', 'swiss_roll', or CSV path",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=None,
        help="Number of output dimensions (overrides config for all algorithms)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable visualization output",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for output plots and embeddings",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser
