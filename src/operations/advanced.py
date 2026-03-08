"""Advanced operations module for the AI Calculation Engine.

Provides matrix decompositions, advanced activations, advanced loss functions,
and statistical utilities.
"""

import numpy as np
from typing import Tuple


def _check_square(matrix: np.ndarray) -> None:
    """Raise ValueError if matrix is not 2D and square."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Operation requires a square matrix, got shape {matrix.shape}")


# --- Decompositions ---

def svd(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Singular Value Decomposition of a matrix.

    Args:
        matrix: Input 2D numpy array.

    Returns:
        Tuple (U, S, Vt) from reduced SVD.

    Raises:
        ValueError: If input is not 2D.
    """
    matrix = np.array(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"SVD requires a 2D matrix, got shape {matrix.shape}")
    U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
    return U, S, Vt


def svd_reconstruct(U: np.ndarray, S: np.ndarray, Vt: np.ndarray) -> np.ndarray:
    """Reconstruct a matrix from its SVD components.

    Args:
        U: Left singular vectors.
        S: Singular values.
        Vt: Right singular vectors (transposed).

    Returns:
        Reconstructed matrix.
    """
    return U @ np.diag(S) @ Vt


def qr_decomposition(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the QR decomposition of a matrix.

    Args:
        matrix: Input 2D numpy array.

    Returns:
        Tuple (Q, R) where Q is orthogonal and R is upper triangular.
    """
    matrix = np.array(matrix, dtype=float)
    Q, R = np.linalg.qr(matrix)
    return Q, R


def cholesky(matrix: np.ndarray) -> np.ndarray:
    """Compute the Cholesky decomposition of a positive-definite matrix.

    Args:
        matrix: Symmetric positive-definite matrix.

    Returns:
        Lower triangular matrix L such that L @ L.T == matrix.

    Raises:
        ValueError: If matrix is not positive-definite.
    """
    matrix = np.array(matrix, dtype=float)
    try:
        L = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("Matrix is not positive-definite; Cholesky decomposition failed.")
    return L


def eigenvalues(matrix: np.ndarray) -> np.ndarray:
    """Compute eigenvalues of a square matrix.

    Args:
        matrix: Square 2D numpy array.

    Returns:
        Array of eigenvalues (may be complex).

    Raises:
        ValueError: If matrix is not square.
    """
    matrix = np.array(matrix, dtype=float)
    _check_square(matrix)
    vals = np.linalg.eig(matrix)[0]
    return vals


def eigenvectors(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors of a square matrix.

    Args:
        matrix: Square 2D numpy array.

    Returns:
        Tuple (values, vectors) where vectors[:,i] is the eigenvector for values[i].

    Raises:
        ValueError: If matrix is not square.
    """
    matrix = np.array(matrix, dtype=float)
    _check_square(matrix)
    vals, vecs = np.linalg.eig(matrix)
    return vals, vecs


# --- Matrix Properties ---

def determinant(matrix: np.ndarray) -> float:
    """Compute the determinant of a square matrix.

    Args:
        matrix: Square 2D numpy array.

    Returns:
        Determinant as a float.

    Raises:
        ValueError: If matrix is not square.
    """
    matrix = np.array(matrix, dtype=float)
    _check_square(matrix)
    return float(np.linalg.det(matrix))


def matrix_inverse(matrix: np.ndarray) -> np.ndarray:
    """Compute the inverse of a square matrix.

    Args:
        matrix: Square 2D numpy array.

    Returns:
        Inverse matrix.

    Raises:
        ValueError: If matrix is singular (|det| < 1e-10).
    """
    matrix = np.array(matrix, dtype=float)
    _check_square(matrix)
    det = np.linalg.det(matrix)
    if abs(det) < 1e-10:
        raise ValueError("Matrix is singular")
    return np.linalg.inv(matrix)


def matrix_rank(matrix: np.ndarray) -> int:
    """Compute the rank of a matrix.

    Args:
        matrix: 2D numpy array.

    Returns:
        Integer rank.
    """
    matrix = np.array(matrix, dtype=float)
    return int(np.linalg.matrix_rank(matrix))


def trace(matrix: np.ndarray) -> float:
    """Compute the trace (sum of diagonal elements) of a matrix.

    Args:
        matrix: 2D numpy array.

    Returns:
        Trace as a float.
    """
    matrix = np.array(matrix, dtype=float)
    return float(np.trace(matrix))


def frobenius_norm(matrix: np.ndarray) -> float:
    """Compute the Frobenius norm of a matrix.

    Args:
        matrix: 2D numpy array.

    Returns:
        Frobenius norm as a float.
    """
    matrix = np.array(matrix, dtype=float)
    return float(np.linalg.norm(matrix, 'fro'))


# --- Solvers ---

def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve the linear system Ax = b.

    Args:
        A: Coefficient matrix (square, 2D).
        b: Right-hand side vector.

    Returns:
        Solution vector x.
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    return np.linalg.solve(A, b)


def least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve the least-squares problem min ||Ax - b||.

    Args:
        A: Coefficient matrix (m x n).
        b: Right-hand side vector (m,).

    Returns:
        Least-squares solution x (n,).
    """
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return x


# --- Advanced Activations ---

def gelu(x: np.ndarray) -> np.ndarray:
    """Gaussian Error Linear Unit activation.

    Uses the tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).

    Args:
        x: Input array.

    Returns:
        GELU-activated array.
    """
    x = np.array(x, dtype=float)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def swish(x: np.ndarray) -> np.ndarray:
    """Swish activation: x * sigmoid(x).

    Args:
        x: Input array.

    Returns:
        Swish-activated array.
    """
    x = np.array(x, dtype=float)
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))))


def elu(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Exponential Linear Unit activation.

    Returns x if x >= 0, else alpha * (exp(x) - 1).

    Args:
        x: Input array.
        alpha: Slope for negative values (default 1.0).

    Returns:
        ELU-activated array.
    """
    x = np.array(x, dtype=float)
    return np.where(x >= 0, x, alpha * (np.exp(x) - 1.0))


def selu(x: np.ndarray) -> np.ndarray:
    """Scaled Exponential Linear Unit activation.

    Args:
        x: Input array.

    Returns:
        SELU-activated array.
    """
    x = np.array(x, dtype=float)
    scale = 1.0507009873554805
    alpha = 1.6732632423543772
    return scale * np.where(x >= 0, x, alpha * (np.exp(x) - 1.0))


def mish(x: np.ndarray) -> np.ndarray:
    """Mish activation: x * tanh(log1p(exp(x))).

    Args:
        x: Input array.

    Returns:
        Mish-activated array.
    """
    x = np.array(x, dtype=float)
    return x * np.tanh(np.log1p(np.exp(x)))


# --- Advanced Loss Functions ---

def huber_loss(y_true: np.ndarray, y_pred: np.ndarray, delta: float = 1.0) -> float:
    """Huber loss: quadratic for small errors, linear for large errors.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted values.
        delta: Threshold between quadratic and linear regions (default 1.0).

    Returns:
        Scalar Huber loss.
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    error = y_true - y_pred
    abs_error = np.abs(error)
    quadratic = 0.5 * error ** 2
    linear = delta * abs_error - 0.5 * delta ** 2
    return float(np.mean(np.where(abs_error <= delta, quadratic, linear)))


def hinge_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Hinge loss for binary classification.

    y_true must be in {-1, 1}.

    Args:
        y_true: True labels in {-1, 1}.
        y_pred: Predicted scores.

    Returns:
        Scalar hinge loss.
    """
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return float(np.mean(np.maximum(0.0, 1.0 - y_true * y_pred)))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Kullback-Leibler divergence KL(p || q).

    Args:
        p: True distribution (will be clipped to [1e-10, 1.0]).
        q: Approximate distribution (will be clipped to [1e-10, 1.0]).

    Returns:
        Scalar KL divergence.
    """
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    return float(np.sum(p * np.log(p / q)))


# --- Statistical Utilities ---

def covariance_matrix(X: np.ndarray) -> np.ndarray:
    """Compute the covariance matrix of a data matrix.

    Args:
        X: Data matrix of shape (samples, features).

    Returns:
        Covariance matrix of shape (features, features).
    """
    X = np.array(X, dtype=float)
    return np.cov(X, rowvar=False)


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Compute the Pearson correlation matrix of a data matrix.

    Args:
        X: Data matrix of shape (samples, features).

    Returns:
        Correlation matrix of shape (features, features).
    """
    X = np.array(X, dtype=float)
    return np.corrcoef(X, rowvar=False)


def pca(X: np.ndarray, n_components: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal Component Analysis via SVD.

    Centers the data and projects onto the top n_components principal components.

    Args:
        X: Data matrix of shape (samples, features).
        n_components: Number of components to keep.

    Returns:
        Tuple (transformed, components, explained_variance_ratio) where:
          - transformed: shape (samples, n_components)
          - components: shape (n_components, features)
          - explained_variance_ratio: shape (n_components,), sums to <= 1.0
    """
    X = np.array(X, dtype=float)
    X_centered = X - np.mean(X, axis=0)
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    components = Vt[:n_components]
    transformed = X_centered @ components.T
    explained_variance = (S ** 2) / (X.shape[0] - 1)
    explained_variance_ratio = explained_variance[:n_components] / np.sum(explained_variance)
    return transformed, components, explained_variance_ratio
