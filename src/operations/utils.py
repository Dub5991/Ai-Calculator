"""
Utility operations for tensor manipulation.
"""

import numpy as np
from ..types import Matrix


def normalize(x: Matrix, axis: int = 0) -> Matrix:
    """L2 normalization."""
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def standardize(x: Matrix) -> Matrix:
    """Standardize (zero mean, unit variance)."""
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def clip(x: Matrix, min_val: float, max_val: float) -> Matrix:
    """Clip values to a range."""
    return np.clip(x, min_val, max_val)


def argmax(x: Matrix, axis: int | None = None) -> np.ndarray:
    """Return indices of maximum values."""
    return np.argmax(x, axis=axis)
