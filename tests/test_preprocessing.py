"""Tests for data preprocessing."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocessing import _scale_cpu


def test_standard_scaling():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 5)).astype(np.float32) * 10 + 5

    X_scaled, params = _scale_cpu(X, "standard")

    assert X_scaled.shape == X.shape
    assert X_scaled.dtype == np.float32
    # Mean should be approximately 0
    np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-5)
    # Std should be approximately 1
    np.testing.assert_allclose(X_scaled.std(axis=0), 1.0, atol=1e-5)


def test_minmax_scaling():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((100, 3)).astype(np.float32)

    X_scaled, params = _scale_cpu(X, "minmax")

    assert X_scaled.min() >= -1e-7
    assert X_scaled.max() <= 1.0 + 1e-7


def test_unknown_method():
    import pytest

    with pytest.raises(ValueError, match="Unknown scaling method"):
        _scale_cpu(np.zeros((10, 2), dtype=np.float32), "unknown")
