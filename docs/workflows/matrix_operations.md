# Matrix Operations Workflow

## Prerequisites

- Python 3.10 or later installed.
- The AI Calculator package installed: `pip install -e .` from the project root.
- Basic familiarity with matrix dimensions (rows x columns) and the concept of dot product.
- NumPy installed (it is a direct dependency and will be installed automatically).

---

## Background

Matrix operations are the computational foundation of almost every operation in this library. A neural network forward pass is a sequence of matrix multiplications interleaved with elementwise activation functions. PCA and SVD decompose matrices to reveal structure. Even loss functions reduce to scalar operations on matrices of predictions and targets.

The `src.operations.linear` module provides the core operations: addition, subtraction, multiplication, division, and transpose. These are thin wrappers around NumPy that enforce consistent conventions across the codebase.

---

## Step-by-Step Instructions

### Step 1: Import the operations

```python
import numpy as np
from src.operations.linear import add_matrices, multiply_matrices, transpose
```

### Step 2: Construct your input matrices

Matrices are standard NumPy 2D arrays. Use `np.array` with nested lists, or generate them with `np.random.randn`, `np.zeros`, `np.eye`, etc.

```python
# A 3x4 matrix (3 rows, 4 columns)
A = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [5.0, 6.0, 7.0, 8.0],
    [9.0, 10.0, 11.0, 12.0],
])

# A 4x2 matrix
B = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [0.0, 0.0],
])
```

Verify shapes before operating:

```python
print(A.shape)  # (3, 4)
print(B.shape)  # (4, 2)
```

### Step 3: Multiply two matrices

Matrix multiplication requires the inner dimensions to match. If A is (m x k) and B is (k x n), the result is (m x n).

```python
C = multiply_matrices(A, B)
print(C.shape)   # (3, 2)
print(C)
# [[ 4.  5.]
#  [12. 13.]
#  [20. 21.]]
```

The function uses `np.dot` internally, which for 2D arrays is identical to the matrix product.

### Step 4: Add matrices elementwise

Addition requires identical shapes. Use it to combine weight matrices, accumulate gradients, or add bias terms.

```python
X = np.array([[1.0, 2.0], [3.0, 4.0]])
Y = np.array([[0.5, 0.5], [0.5, 0.5]])

Z = add_matrices(X, Y)
print(Z)
# [[1.5 2.5]
#  [3.5 4.5]]
```

### Step 5: Transpose a matrix

Transpose swaps rows and columns. A (3 x 4) matrix becomes (4 x 3). This is commonly needed when computing a weight matrix for a subsequent layer or when preparing inputs for matrix multiplication.

```python
A_T = transpose(A)
print(A_T.shape)  # (4, 3)
```

### Step 6: Chain operations

Real workflows chain these operations. A common pattern is computing a weighted sum followed by a bias addition:

```python
# Simulated: output = A @ W + bias
W = np.random.randn(4, 3)
bias = np.zeros((3, 3))

pre_activation = add_matrices(multiply_matrices(A, W), bias)
print(pre_activation.shape)  # (3, 3)
```

Another common chain: compute A^T @ A, which produces a (features x features) square matrix useful for computing covariance or Gram matrices.

```python
gram = multiply_matrices(transpose(A), A)
print(gram.shape)  # (4, 4)
```

### Step 7: Verify symmetry when expected

The Gram matrix A^T @ A is always symmetric. A quick sanity check:

```python
assert np.allclose(gram, gram.T), "Gram matrix should be symmetric"
```

---

## What to Expect

- `multiply_matrices(A, B)` where A is (m x k) and B is (k x n) always returns shape (m x n).
- `add_matrices(A, B)` returns the same shape as both inputs; it will raise a `ValueError` if shapes differ.
- `transpose(A)` on a (m x n) matrix returns (n x m). For 1D vectors, the shape does not change; use `reshape` to convert a 1D vector to a column vector if needed: `v.reshape(-1, 1)`.
- Values in multiplied matrices can grow large if inputs have large magnitudes. When working in neural network contexts, normalize or standardize inputs first (see `model_training_pipeline.md`).

---

## Troubleshooting

**ValueError: shapes (M, K) and (J, N) not aligned: K != J**

The inner dimensions do not match for matrix multiplication. Check `A.shape` and `B.shape`. If you intended to compute an outer product or a different operation, consider reshaping.

```python
# Wrong: (3, 4) @ (3, 2) fails
# Correct: (3, 4) @ (4, 2) succeeds, or transpose first
result = multiply_matrices(A, B)   # B must have 4 rows
```

**Result contains NaN or Inf**

This occurs when inputs contain very large values. Cap inputs with `np.clip` or standardize them before operating:

```python
from src.operations.utils import standardize
A_safe = standardize(A)
```

**add_matrices raises a broadcast error**

NumPy will attempt to broadcast arrays with compatible but not identical shapes. The wrapper does not suppress this. Ensure both inputs have the same shape, or explicitly reshape before calling.

---

## Worked Example End-to-End

This example simulates a two-layer linear transformation: project a batch of 5 samples from 4-dimensional input space to 3-dimensional hidden space, then to a 2-dimensional output space.

```python
import numpy as np
from src.operations.linear import multiply_matrices, add_matrices, transpose

# Batch of 5 samples, each with 4 features
X = np.random.randn(5, 4)

# Layer 1 weights: project 4 features -> 3 hidden units
W1 = np.random.randn(4, 3) * 0.1
b1 = np.zeros((1, 3))

# Layer 2 weights: project 3 hidden -> 2 outputs
W2 = np.random.randn(3, 2) * 0.1
b2 = np.zeros((1, 2))

# Forward pass (no activation, pure linear)
hidden = add_matrices(multiply_matrices(X, W1), b1)   # (5, 3)
output = add_matrices(multiply_matrices(hidden, W2), b2)  # (5, 2)

print("Input shape:", X.shape)         # (5, 4)
print("Hidden shape:", hidden.shape)   # (5, 3)
print("Output shape:", output.shape)   # (5, 2)

# Verify: reconstruct W1 from its transpose
W1_reconstructed = transpose(transpose(W1))
assert np.allclose(W1, W1_reconstructed)
print("Transpose round-trip verified.")
```

---

## Next Steps / Related Workflows

- Add non-linearity between layers: see `activation_functions.md`.
- Compute loss against targets after the forward pass: see `loss_functions.md`.
- Decompose weight matrices to study their structure: see `decompositions.md`.
- Normalize inputs before the forward pass: see `model_training_pipeline.md`.
