"""
Activation functions for neural networks.
"""

import numpy as np
from ..types import Matrix


def relu(x: Matrix) -> Matrix:
    """ReLU activation: max(0, x)."""
    return np.maximum(0, x)


def leaky_relu(x: Matrix, alpha: float = 0.01) -> Matrix:
    """Leaky ReLU activation: max(alpha*x, x)."""
    return np.where(x > 0, x, alpha * x)


def sigmoid(x: Matrix) -> Matrix:
    """Sigmoid activation: 1 / (1 + exp(-x))."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def tanh_activation(x: Matrix) -> Matrix:
    """Tanh activation."""
    return np.tanh(x)


def softmax(x: Matrix) -> Matrix:
    """Softmax activation (row-wise normalization)."""
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)
