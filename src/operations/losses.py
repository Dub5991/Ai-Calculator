"""
Loss functions for model training.
"""

import numpy as np
from ..types import Matrix


def mse_loss(y_true: Matrix, y_pred: Matrix) -> float:
    """Mean Squared Error loss."""
    return float(np.mean((y_true - y_pred) ** 2))


def mae_loss(y_true: Matrix, y_pred: Matrix) -> float:
    """Mean Absolute Error loss."""
    return float(np.mean(np.abs(y_true - y_pred)))


def cross_entropy_loss(y_true: Matrix, y_pred: Matrix) -> float:
    """Cross-entropy loss (binary/multiclass)."""
    y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
    return float(-np.mean(y_true * np.log(y_pred)))
