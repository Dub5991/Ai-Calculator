# Model Training Pipeline Workflow

## Prerequisites

- Python 3.10 or later installed.
- The AI Calculator package installed: `pip install -e .` from the project root.
- Understanding of matrix operations (see `matrix_operations.md`).
- Familiarity with activation functions (see `activation_functions.md`).
- Familiarity with loss functions (see `loss_functions.md`).

This workflow ties together every component of the library into a minimal but complete supervised
learning pipeline: data preprocessing, a forward pass with activations, loss computation,
conceptual gradient descent, and evaluation.

---

## Background

Training a neural network or linear model is an iterative process:

1. Preprocess data (normalize or standardize features).
2. Initialize parameters (weights and biases).
3. Forward pass: compute predictions by propagating inputs through layers with activations.
4. Loss computation: measure how wrong the predictions are.
5. Backward pass: compute gradients of the loss with respect to parameters.
6. Update parameters: subtract a fraction (the learning rate) of the gradient.
7. Repeat for many iterations (epochs) or mini-batches.

The AI Calculator does not implement automatic differentiation, so gradient computation in this
workflow is done manually for a single linear layer. The concepts generalize to deeper networks.

---

## Step-by-Step Instructions

### Step 1: Import all required components

```python
import numpy as np
from src.operations.linear import multiply_matrices, add_matrices, transpose
from src.operations.activations import relu, sigmoid, softmax
from src.operations.losses import mse_loss, cross_entropy_loss
from src.operations.advanced import huber_loss
from src.operations.utils import normalize, standardize
```

---

## Data Preprocessing

### Step 2: Generate or load raw data

```python
np.random.seed(0)

# 200 training samples, 4 input features
n_samples, n_features = 200, 4
X_raw = np.random.randn(n_samples, n_features) * 10 + 5   # Mean ~5, std ~10

# Regression target: a noisy linear function of features
true_weights = np.array([1.5, -2.0, 0.5, 3.0])
y_regression = X_raw @ true_weights + np.random.randn(n_samples) * 2.0

# Binary classification target
y_binary = (y_regression > np.median(y_regression)).astype(float).reshape(-1, 1)
```

### Step 3: Standardize features (zero mean, unit variance)

Standardization is the most common preprocessing step for neural networks. It ensures that no
single feature dominates due to its scale, and it makes gradient descent more stable.

```python
X = standardize(X_raw)
print("Before standardize - mean:", np.round(np.mean(X_raw, axis=0), 2))
print("After standardize  - mean:", np.round(np.mean(X, axis=0), 6))
print("After standardize  - std: ", np.round(np.std(X, axis=0), 6))
```

After `standardize`, each feature should have mean approximately 0 and standard deviation
approximately 1. The function standardizes globally (across all elements), not per-column.
For per-column standardization, apply it column by column or use NumPy directly.

### Step 4: L2 normalize (alternative to standardization)

For inputs where the direction matters more than magnitude (e.g., embedding vectors, text
features), L2 normalization maps each sample to the unit hypersphere.

```python
X_norm = normalize(X_raw, axis=1)   # axis=1 normalizes each row (sample) independently
norms = np.linalg.norm(X_norm, axis=1)
print("Row norms after normalize:", np.round(norms[:5], 6))
# Should all be approximately 1.0
```

For the remainder of this workflow, use `X` (the standardized version).

---

## Forward Pass with Activations

### Step 5: Initialize model parameters

Use small random weights to break symmetry. Scaling by 0.01 prevents saturation in early training.

```python
# Two-layer network: 4 inputs -> 8 hidden -> 1 output
n_hidden = 8

W1 = np.random.randn(n_features, n_hidden) * 0.01
b1 = np.zeros((1, n_hidden))

W2 = np.random.randn(n_hidden, 1) * 0.01
b2 = np.zeros((1, 1))
```

### Step 6: Compute the forward pass (regression)

```python
# Layer 1: linear transformation + ReLU activation
Z1 = add_matrices(multiply_matrices(X, W1), b1)   # (200, 8)
A1 = relu(Z1)                                       # (200, 8) -- non-negative activations

# Layer 2: linear output (no activation for regression)
Z2 = add_matrices(multiply_matrices(A1, W2), b2)   # (200, 1)
y_pred = Z2                                          # Raw output for regression

print("Z1 shape:", Z1.shape)   # (200, 8)
print("A1 shape:", A1.shape)   # (200, 8)
print("y_pred shape:", y_pred.shape)  # (200, 1)
```

### Step 7: Compute the forward pass (binary classification)

For classification, apply sigmoid to the output layer to produce probabilities.

```python
# Same layers, but sigmoid on the output
y_pred_class = sigmoid(Z2)   # (200, 1) -- probabilities in (0, 1)
print("Sample predictions (class):", np.round(y_pred_class[:5, 0], 4))
```

---

## Loss Computation

### Step 8: Compute regression loss

```python
y_true_col = y_regression.reshape(-1, 1)   # Ensure shape (200, 1)
loss_mse = mse_loss(y_true_col, y_pred)
loss_huber = huber_loss(y_true_col, y_pred, delta=1.0)
print(f"MSE loss:   {loss_mse:.6f}")
print(f"Huber loss: {loss_huber:.6f}")
```

At initialization with near-zero weights, the predictions are near zero and the loss reflects
the variance of the targets. As training proceeds (Step 9), this loss should decrease.

### Step 9: Compute classification loss

```python
loss_ce = cross_entropy_loss(y_binary, y_pred_class)
print(f"Cross-entropy loss: {loss_ce:.6f}")
# Expected: approximately 0.693 (log(2)) for a random classifier on balanced binary data
```

---

## Gradient Descent (Conceptual Manual Update)

### Step 10: Compute gradients for the output layer

For a linear output with MSE loss, the gradient of the loss with respect to W2 is:
  dL/dW2 = A1.T @ (2 * (y_pred - y_true) / n)

```python
n = X.shape[0]
learning_rate = 0.01

# Gradient of MSE w.r.t. Z2 (output pre-activation)
dZ2 = 2.0 * (y_pred - y_true_col) / n   # (200, 1)

# Gradient w.r.t. W2: chain rule
dW2 = multiply_matrices(transpose(A1), dZ2)   # (8, 1)
db2 = np.mean(dZ2, axis=0, keepdims=True)      # (1, 1)

# Gradient flowing back through layer 2 weights to layer 1
dA1 = multiply_matrices(dZ2, transpose(W2))    # (200, 8)

# Gradient through ReLU: zero where Z1 was negative
dZ1 = dA1 * (Z1 > 0).astype(float)            # (200, 8)

# Gradient w.r.t. W1
dW1 = multiply_matrices(transpose(X), dZ1)     # (4, 8)
db1 = np.mean(dZ1, axis=0, keepdims=True)      # (1, 8)
```

### Step 11: Update parameters

```python
W2 = W2 - learning_rate * dW2
b2 = b2 - learning_rate * db2
W1 = W1 - learning_rate * dW1
b1 = b1 - learning_rate * db1

# Recompute loss after one update step
Z1_new = add_matrices(multiply_matrices(X, W1), b1)
A1_new = relu(Z1_new)
Z2_new = add_matrices(multiply_matrices(A1_new, W2), b2)
loss_after = mse_loss(y_true_col, Z2_new)
print(f"Loss before update: {loss_mse:.6f}")
print(f"Loss after update:  {loss_after:.6f}")
```

A decrease in loss confirms that the gradient descent step moved the parameters in the correct
direction. A single step with small learning rate produces a modest decrease.

---

## Full Mini-Example: Training Loop

This condensed loop runs 100 gradient descent steps and tracks loss over time.

```python
import numpy as np
from src.operations.linear import multiply_matrices, add_matrices, transpose
from src.operations.activations import relu
from src.operations.losses import mse_loss
from src.operations.utils import standardize

np.random.seed(1)

# Data
n, d, h = 100, 4, 8
X_data = standardize(np.random.randn(n, d) * 5)
y_data = (X_data @ np.array([1.0, -1.0, 0.5, 2.0]) + 0.5 * np.random.randn(n)).reshape(-1, 1)

# Initialize weights
W1 = np.random.randn(d, h) * 0.01
b1 = np.zeros((1, h))
W2 = np.random.randn(h, 1) * 0.01
b2 = np.zeros((1, 1))

lr = 0.05
losses = []

for epoch in range(100):
    # Forward pass
    Z1 = add_matrices(multiply_matrices(X_data, W1), b1)
    A1 = relu(Z1)
    Z2 = add_matrices(multiply_matrices(A1, W2), b2)

    # Loss
    loss = mse_loss(y_data, Z2)
    losses.append(loss)

    # Backward pass
    dZ2 = 2.0 * (Z2 - y_data) / n
    dW2 = multiply_matrices(transpose(A1), dZ2)
    db2 = np.mean(dZ2, axis=0, keepdims=True)
    dA1 = multiply_matrices(dZ2, transpose(W2))
    dZ1 = dA1 * (Z1 > 0).astype(float)
    dW1 = multiply_matrices(transpose(X_data), dZ1)
    db1 = np.mean(dZ1, axis=0, keepdims=True)

    # Update
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:3d}  MSE: {loss:.6f}")

print(f"Final loss: {losses[-1]:.6f}  (started at {losses[0]:.6f})")
```

---

## Evaluation Metrics

After training, evaluate on held-out data:

```python
# Split: use first 80 samples for training evaluation, last 20 for test
X_test = standardize(np.random.randn(20, d) * 5)
y_test = (X_test @ np.array([1.0, -1.0, 0.5, 2.0]) + 0.5 * np.random.randn(20)).reshape(-1, 1)

# Predict
Z1_t = add_matrices(multiply_matrices(X_test, W1), b1)
A1_t = relu(Z1_t)
y_test_pred = add_matrices(multiply_matrices(A1_t, W2), b2)

test_mse = mse_loss(y_test, y_test_pred)
from src.operations.losses import mae_loss
test_mae = mae_loss(y_test, y_test_pred)
print(f"Test MSE: {test_mse:.4f}")
print(f"Test MAE: {test_mae:.4f}")
```

---

## What to Expect

- After 100 steps with a small learning rate, MSE should decrease significantly from its initial
  value (which approximates the variance of the targets).
- If loss increases, the learning rate is too large. Reduce by a factor of 10.
- If loss does not decrease at all, check that gradient signs are correct: subtract gradient,
  do not add it.
- Test MSE should be close to training MSE for a simple linear problem with sufficient data.
  A large gap indicates overfitting.

---

## Troubleshooting

**Loss explodes (becomes NaN or very large)**

The learning rate is too large, causing parameter updates that overshoot. Reduce `lr` by 10x.
Also confirm that inputs are standardized; unstandardized inputs with large magnitudes amplify
gradient magnitudes.

**Loss plateaus immediately at a high value**

ReLU neurons may all be dead (outputting zero). Check `A1` for all-zero rows. Consider:
- Reducing the weight initialization scale (multiply by 0.001 instead of 0.01).
- Using `leaky_relu` from `src.operations.activations` instead of `relu`.
- Increasing the learning rate slightly.

**Predictions are all identical**

Weight symmetry: if all weights are initialized to the same value, all hidden units compute
identical values and receive identical gradients. Always use random initialization, not zeros.

---

## Next Steps / Related Workflows

- Explore different activation functions for the hidden layer: see `activation_functions.md`.
- Experiment with different loss functions for the output: see `loss_functions.md`.
- Use PCA to reduce input dimensionality before training: see `decompositions.md`.
- Review matrix operation fundamentals underlying the forward pass: see `matrix_operations.md`.
