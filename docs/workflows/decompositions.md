# Matrix Decompositions Workflow

## Prerequisites

- Python 3.10 or later installed.
- The AI Calculator package installed: `pip install -e .` from the project root.
- Comfort with matrix multiplication and transpose (see `matrix_operations.md`).
- Basic linear algebra concepts: rank, eigenvalues, positive-definiteness.

---

## Background

Matrix decompositions factor a matrix into a product of simpler matrices. Different decompositions
expose different structural properties and are suited to different downstream tasks. The AI
Calculator provides four decompositions in `src.operations.advanced`:

- `svd` / `svd_reconstruct` -- Singular Value Decomposition: general-purpose, works on any matrix.
- `qr_decomposition` -- QR: orthogonal-triangular factoring, good for solving least-squares problems.
- `eigenvalues` / `eigenvectors` -- eigendecomposition of square matrices; essential for PCA and stability analysis.
- `cholesky` -- Cholesky factoring of symmetric positive-definite matrices; used for sampling and solving systems.
- `pca` -- Principal Component Analysis built on SVD; reduces dimensionality while preserving variance.

---

## Step-by-Step Instructions

### Step 1: Import the decomposition functions

```python
import numpy as np
from src.operations.advanced import (
    svd, svd_reconstruct,
    qr_decomposition,
    eigenvalues, eigenvectors,
    cholesky,
    pca,
    solve_linear_system,
)
```

---

## SVD: Singular Value Decomposition

SVD factors any m x n matrix A into three matrices: A = U @ diag(S) @ Vt, where:
- U is an (m x k) matrix with orthonormal columns (left singular vectors)
- S is a (k,) vector of non-negative singular values in descending order
- Vt is a (k x n) matrix with orthonormal rows (right singular vectors, transposed)

k = min(m, n) for the reduced form returned by this library.

### Step 2: Compute SVD of a data matrix

```python
# A data matrix: 6 observations, 4 features
A = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 6.0, 7.0, 8.0],
    [2.0, 1.0, 4.0, 2.0],
    [3.0, 3.0, 3.0, 3.0],
    [0.0, 1.0, 2.0, 3.0],
    [4.0, 2.0, 1.0, 0.0],
])

U, S, Vt = svd(A)
print("U shape:", U.shape)   # (6, 4)  -- left singular vectors
print("S shape:", S.shape)   # (4,)    -- singular values
print("Vt shape:", Vt.shape) # (4, 4)  -- right singular vectors (transposed)
print("Singular values:", np.round(S, 4))
```

### Step 3: Interpret the singular values

Singular values indicate how much variance each component captures. Large values correspond to
directions of high variance; near-zero values indicate redundancy or noise. The effective rank
of the matrix is the number of singular values significantly above zero.

```python
# Proportion of variance explained by each singular value
variance_explained = S**2 / np.sum(S**2)
cumulative = np.cumsum(variance_explained)
for i, (v, c) in enumerate(zip(variance_explained, cumulative)):
    print(f"  Component {i+1}: {v:.4f} ({c:.4f} cumulative)")
```

### Step 4: Low-rank approximation using svd_reconstruct

Reconstruct the matrix using only the top k singular values to obtain a rank-k approximation.
This is the basis of image compression, collaborative filtering, and latent semantic analysis.

```python
k = 2  # keep only the top 2 components
A_approx = svd_reconstruct(U[:, :k], S[:k], Vt[:k, :])
print("Original A:")
print(np.round(A, 2))
print("Rank-2 approximation:")
print(np.round(A_approx, 2))

# Full reconstruction (k = min(m,n)) recovers the original exactly
A_full = svd_reconstruct(U, S, Vt)
assert np.allclose(A, A_full, atol=1e-10), "Full reconstruction should match original"
print("Full reconstruction verified.")
```

---

## QR Decomposition: Solving Least Squares

QR factors a matrix A into Q (orthogonal, Q^T @ Q = I) and R (upper triangular). It is the
numerically stable way to solve least-squares problems of the form: minimize ||Ax - b||.

### Step 5: Compute QR decomposition

```python
# Overdetermined system: 5 equations, 3 unknowns (least-squares scenario)
A_ls = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 10.0],
    [1.0, 0.0, 2.0],
    [3.0, 1.0, 1.0],
])

Q, R = qr_decomposition(A_ls)
print("Q shape:", Q.shape)   # (5, 3)
print("R shape:", R.shape)   # (3, 3) upper triangular
```

### Step 6: Verify the QR factorization

```python
# Q should be orthogonal: Q^T @ Q = I
assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-10), "Q is not orthogonal"

# Reconstruction: Q @ R should equal the original
assert np.allclose(Q @ R, A_ls, atol=1e-10), "QR reconstruction failed"
print("QR factorization verified.")
```

### Step 7: Use QR to solve a linear system

For square, full-rank systems you can use `solve_linear_system` directly. For overdetermined
systems, use `qr_decomposition` manually or rely on the least-squares solver.

```python
# Square system: exact solution
A_sq = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([5.0, 10.0])
x = solve_linear_system(A_sq, b)
print("Solution x:", np.round(x, 4))
print("Verification A @ x:", np.round(A_sq @ x, 4))  # Should equal b
```

---

## Eigenvalue Decomposition: Understanding Structure and PCA

Eigenvalues and eigenvectors reveal the intrinsic structure of a square matrix. For symmetric
matrices (such as covariance matrices), eigenvalues are always real and eigenvectors are orthogonal.

### Step 8: Compute eigenvalues and eigenvectors

```python
# Covariance-like symmetric matrix
C = np.array([
    [4.0, 2.0, 1.0],
    [2.0, 5.0, 3.0],
    [1.0, 3.0, 6.0],
])

vals, vecs = eigenvectors(C)
print("Eigenvalues:", np.round(vals.real, 4))
print("Eigenvectors (columns):")
print(np.round(vecs.real, 4))
```

The largest eigenvalue corresponds to the direction of maximum variance. In PCA, these eigenvectors
become the principal components.

### Step 9: PCA for dimensionality reduction

```python
# Data matrix: 100 samples, 5 features (generated data)
np.random.seed(42)
X_raw = np.random.randn(100, 5)
# Add correlation structure
X_raw[:, 1] = X_raw[:, 0] * 0.8 + np.random.randn(100) * 0.2
X_raw[:, 2] = X_raw[:, 0] * 0.5 + np.random.randn(100) * 0.5

transformed, components, explained_ratio = pca(X_raw, n_components=2)
print("Transformed shape:", transformed.shape)  # (100, 2)
print("Explained variance ratio:", np.round(explained_ratio, 4))
print("Total variance explained:", round(float(np.sum(explained_ratio)), 4))
```

A high explained variance ratio (e.g., > 0.90 for 2 components) means that two dimensions
capture most of the information in the original 5-dimensional data.

---

## Cholesky Decomposition: Sampling and Covariance

Cholesky factors a symmetric positive-definite matrix A into L @ L.T, where L is lower
triangular. It is useful for:
- Drawing samples from a multivariate Gaussian distribution.
- Solving systems involving covariance matrices efficiently.
- Verifying that a matrix is positive-definite.

### Step 10: Compute Cholesky and use it to sample

```python
# A valid covariance matrix (symmetric positive-definite)
Sigma = np.array([
    [2.0, 0.8],
    [0.8, 1.5],
])

L = cholesky(Sigma)
print("L (lower triangular):")
print(np.round(L, 4))

# Verify: L @ L.T should recover Sigma
assert np.allclose(L @ L.T, Sigma, atol=1e-10), "Cholesky reconstruction failed"
print("Cholesky verified.")

# Draw 1000 samples from N(0, Sigma) using L
n_samples = 1000
z = np.random.randn(n_samples, 2)     # Standard normal samples
samples = z @ L.T                      # Transform to have covariance Sigma
empirical_cov = np.cov(samples, rowvar=False)
print("Target covariance:", Sigma)
print("Empirical covariance (approx):", np.round(empirical_cov, 3))
```

---

## When to Use Each Decomposition

| Decomposition | Input Requirements | Use When |
|---|---|---|
| SVD | Any 2D matrix | Low-rank approximation, PCA, image compression, condition number |
| QR | Any 2D matrix | Solving least-squares, numerically stable linear systems |
| Eigenvalue | Square matrix | Stability analysis, covariance structure, PCA from scratch |
| Cholesky | Symmetric positive-definite | Multivariate Gaussian sampling, efficient covariance solves |
| PCA | Any data matrix (samples x features) | Dimensionality reduction, visualization, noise removal |

---

## What to Expect

- `svd(A)` on an (m x n) matrix returns U of shape (m, k), S of shape (k,), Vt of shape (k, n)
  where k = min(m, n). Singular values are always non-negative and in descending order.
- `qr_decomposition(A)` returns Q (m x min(m,n)) and R (min(m,n) x n). R is upper triangular.
- `eigenvalues(A)` may return complex numbers for non-symmetric matrices. Use `.real` to extract
  the real part when you know eigenvalues should be real (e.g., for symmetric matrices).
- `cholesky(A)` raises `ValueError` if A is not positive-definite. A positive-definite matrix
  has all positive eigenvalues and is symmetric.
- `pca(X, n_components)` centers the data internally. Do not pre-center; or if you do, be aware
  that centering will be applied again.

---

## Troubleshooting

**cholesky raises ValueError: Matrix is not positive-definite**

The matrix has zero or negative eigenvalues. Common causes:
- The matrix is not symmetric (floating-point rounding). Symmetrize it: `A = (A + A.T) / 2`.
- The matrix is rank-deficient (not full rank). Add a small regularization term: `A += 1e-6 * np.eye(A.shape[0])`.

```python
A_bad = np.array([[1.0, 2.0], [2.0, 1.0]])  # Not positive-definite (eigenvalue -1)
A_fixed = A_bad + 2.0 * np.eye(2)           # Add 2 to diagonal to make it positive-definite
L = cholesky(A_fixed)
```

**SVD reconstruction does not match the original**

You discarded singular values (low-rank approximation). Full reconstruction requires all k
components. Confirm you are passing U, S, Vt with all k components:

```python
U, S, Vt = svd(A)
A_full = svd_reconstruct(U, S, Vt)  # All components -- exact reconstruction
```

**eigenvalues returns complex numbers unexpectedly**

Non-symmetric matrices can have complex eigenvalues. If your matrix should be symmetric
(e.g., a covariance matrix), check for asymmetry and correct it before calling eigenvalues.

---

## Next Steps / Related Workflows

- Use PCA as a preprocessing step before model training: see `model_training_pipeline.md`.
- Understand how to construct the data matrices fed to decompositions: see `matrix_operations.md`.
- SVD can be used to compute a pseudo-inverse for solving underdetermined systems; the `solve_linear_system` function handles the square case.
