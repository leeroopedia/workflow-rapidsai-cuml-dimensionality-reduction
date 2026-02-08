# GPU-Accelerated Dimensionality Reduction with cuML

> Reduce high-dimensional data to 2D/3D representations using GPU-accelerated PCA, UMAP, and t-SNE from NVIDIA RAPIDS cuML.

## Overview

### What is this?

A workflow for reducing high-dimensional datasets to lower dimensions using three complementary algorithms running on NVIDIA GPUs. It takes data with many features (e.g., images, gene expression, sensor readings) and produces compact representations suitable for visualization, feature extraction, or downstream machine learning.

### Why use this?

Dimensionality reduction on large datasets is computationally expensive. CPU-based implementations of UMAP and t-SNE can take minutes to hours on datasets with tens of thousands of samples. cuML's GPU implementations provide significant speedups (often 10-100x) while maintaining the same scikit-learn-compatible API. This workflow wraps all three algorithms with consistent configuration, automatic GPU/CPU fallback, and built-in visualization.

### When to use this?

Use this workflow when you need to:

- **Visualize** high-dimensional data in 2D scatter plots to identify clusters or patterns
- **Compress** features before feeding them into a downstream ML model
- **Explore** manifold structure in datasets with complex non-linear relationships
- **Compare** how different reduction methods reveal structure in your data

**Example use cases:**
- Visualizing clusters in single-cell RNA-seq data (10,000+ genes per cell)
- Reducing image feature vectors for nearest-neighbor search
- Exploratory analysis of high-dimensional sensor or IoT data
- Preprocessing step before clustering or classification

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x drivers (for GPU acceleration)
- cuML 24.10+ (falls back to scikit-learn on CPU if unavailable)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-rapidsai-cuml-dimensionality-reduction.git
cd workflow-rapidsai-cuml-dimensionality-reduction
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run PCA, UMAP, and t-SNE on the digits dataset with default settings
python scripts/run_reduction.py

# Run only UMAP on the iris dataset
python scripts/run_reduction.py --algorithm umap --dataset iris

# Run PCA with custom config and no visualization
python scripts/run_reduction.py --algorithm pca --no-plot
```

---

## Project Structure

```
workflow-rapidsai-cuml-dimensionality-reduction/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml               # Default parameters for all algorithms
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py              # Dataset loading (built-in + CSV)
│   │   └── preprocessing.py       # Feature scaling (GPU/CPU)
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── pca.py                 # PCA with GPU/CPU fallback
│   │   ├── umap_reducer.py        # UMAP with GPU/CPU fallback
│   │   └── tsne.py                # t-SNE with GPU/CPU fallback
│   └── utils/
│       ├── __init__.py
│       ├── config.py              # YAML config + CLI argument parsing
│       └── visualization.py       # Embedding scatter plots
├── scripts/
│   ├── run_reduction.py           # Main entry point: run algorithms
│   ├── transform_new_data.py      # Demo: apply model to new data
│   └── benchmark.py               # GPU vs CPU performance comparison
└── tests/
    ├── __init__.py
    ├── test_loader.py
    └── test_preprocessing.py
```

**Why this structure?** The repository separates data handling, algorithm logic, and utilities into distinct modules under `src/`. Each algorithm has its own file with a consistent interface (`run_*` functions returning typed result dataclasses). Scripts in `scripts/` serve as entry points that compose these modules. This makes it straightforward to use individual algorithms programmatically or swap in different datasets without modifying algorithm code.

---

## Configuration

All parameters are set in `config/default.yaml` and can be overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.source` | Dataset: `digits`, `iris`, `blobs`, `swiss_roll`, or CSV path | `digits` |
| `data.scale` | Apply StandardScaler before reduction | `true` |
| `algorithm` | Which algorithm(s) to run: `pca`, `umap`, `tsne`, `all` | `all` |
| `pca.n_components` | Number of principal components to keep | `2` |
| `pca.svd_solver` | SVD solver: `auto`, `full`, `jacobi` | `auto` |
| `umap.n_neighbors` | Neighborhood size (controls local vs global) | `15` |
| `umap.min_dist` | Minimum embedding distance (controls clustering tightness) | `0.1` |
| `umap.build_algo` | KNN algorithm: `auto`, `brute_force_knn`, `nn_descent` | `auto` |
| `tsne.perplexity` | Effective number of neighbors (5-50 typical) | `30.0` |
| `tsne.method` | Approximation: `fft` (fastest), `barnes_hut`, `exact` | `fft` |
| `tsne.max_iter` | Maximum optimization iterations | `1000` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps matching the cuML dimensionality reduction pipeline:

**1. Data Preparation** — Load data and apply feature scaling. Scaling is important for distance-based methods (UMAP, t-SNE) and ensures equal feature contribution for PCA.

**2. Algorithm Selection** — Choose PCA (linear, fast, invertible), UMAP (non-linear, supports transform), or t-SNE (best 2D visualization). Use `--algorithm all` to compare.

**3. Model Fitting** — The GPU kernel computes the embedding. PCA uses SVD eigendecomposition; UMAP builds a KNN graph and optimizes layout; t-SNE optimizes KL divergence via gradient descent.

**4. Embedding Extraction** — Results are returned as NumPy arrays. PCA also provides `explained_variance_ratio_` for assessing information retention.

**5. Transformation of New Data** — PCA and UMAP support `transform()` for projecting unseen data. t-SNE requires a full refit. See `scripts/transform_new_data.py` for a demonstration.

### Algorithm Selection Guide

| Criterion | PCA | UMAP | t-SNE |
|-----------|-----|------|-------|
| Reduction type | Linear | Non-linear | Non-linear |
| Preserves | Global variance | Local + global structure | Local neighborhoods |
| `transform()` new data | Yes | Yes | No |
| `inverse_transform()` | Yes | Optional | No |
| Deterministic | Yes | No (use `random_state`) | No (use `random_state`) |
| Output dimensions | Any | Any | 2 only |
| Speed (large data) | Fastest | Fast | Slowest |

### Advanced Options

```bash
# Custom YAML config
python scripts/run_reduction.py --config config/my_experiment.yaml

# Benchmark GPU vs CPU performance
python scripts/benchmark.py --algorithm all --max-samples 10000

# Transform new data with a fitted model
python scripts/transform_new_data.py --algorithm umap --dataset digits
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout. Run type checking with:

```bash
pip install mypy
mypy src/ --ignore-missing-imports
```

---

## References

- [RAPIDS cuML Documentation](https://docs.rapids.ai/api/cuml/stable/)
- [cuML GitHub Repository](https://github.com/rapidsai/cuml)
- [UMAP: Uniform Manifold Approximation and Projection](https://arxiv.org/abs/1802.03426)
- [t-SNE: Visualizing Data using t-Distributed Stochastic Neighbor Embedding](https://jmlr.org/papers/v9/vandermaaten08a.html)
- [scikit-learn Dimensionality Reduction](https://scikit-learn.org/stable/modules/decomposition.html)

---

## License

Apache-2.0 — consistent with the RAPIDS cuML project.
