"""
Core linear algebra operations for AI calculations.
"""

import numpy as np
from ..types import Matrix


def add_matrices(matrix_a: Matrix, matrix_b: Matrix) -> Matrix:
    """Add two matrices elementwise."""
    return np.add(matrix_a, matrix_b)


def subtract_matrices(matrix_a: Matrix, matrix_b: Matrix) -> Matrix:
    """Subtract matrix_b from matrix_a elementwise."""
    return np.subtract(matrix_a, matrix_b)


def multiply_matrices(matrix_a: Matrix, matrix_b: Matrix) -> Matrix:
    """Matrix multiply using dot product."""
    return np.dot(matrix_a, matrix_b)


def divide_matrices(matrix_a: Matrix, matrix_b: Matrix) -> Matrix:
    """Divide matrix_a by matrix_b elementwise."""
    return matrix_a / matrix_b


def transpose(matrix: Matrix) -> Matrix:
    """Transpose a matrix."""
    return np.transpose(matrix)


def matmul_batch(a: Matrix, b: Matrix) -> Matrix:
    """Batch matrix multiply for 3D tensors."""
    if a.ndim == 2:
        a = a[np.newaxis, :, :]
    if b.ndim == 2:
        b = b[np.newaxis, :, :]
    return np.matmul(a, b)
