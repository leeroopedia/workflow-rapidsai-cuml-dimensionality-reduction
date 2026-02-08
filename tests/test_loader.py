"""Tests for data loading utilities."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset


def test_load_digits():
    X, y, name = load_dataset("digits")
    assert name == "digits"
    assert X.shape == (1797, 64)
    assert y is not None
    assert len(np.unique(y)) == 10
    assert X.dtype == np.float32


def test_load_iris():
    X, y, name = load_dataset("iris")
    assert name == "iris"
    assert X.shape == (150, 4)
    assert y is not None
    assert X.dtype == np.float32


def test_load_blobs():
    X, y, name = load_dataset("blobs", n_samples=500)
    assert name == "blobs"
    assert X.shape[0] == 500
    assert X.shape[1] == 50
    assert y is not None


def test_load_swiss_roll():
    X, y, name = load_dataset("swiss_roll", n_samples=300)
    assert name == "swiss_roll"
    assert X.shape[0] == 300
    assert X.shape[1] == 3


def test_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown dataset source"):
        load_dataset("nonexistent")


def test_missing_csv():
    with pytest.raises(FileNotFoundError):
        load_dataset("/tmp/does_not_exist.csv")
