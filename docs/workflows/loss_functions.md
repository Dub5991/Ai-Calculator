# Loss Functions Workflow

## Prerequisites

- Python 3.10 or later installed.
- The AI Calculator package installed: `pip install -e .` from the project root.
- Understanding of what a forward pass produces (predictions as a matrix or vector).
- Familiarity with activation functions, particularly sigmoid and softmax, since they determine
  the form predictions take before loss computation (see `activation_functions.md`).

---

## Background

A loss function (also called a cost function or objective function) measures how far the model's
predictions are from the true targets. During training, minimizing the loss drives the model to
produce better predictions. The choice of loss function must match the structure of the task:

- Regression tasks (predicting continuous values): MSE, MAE, or Huber loss.
- Binary classification (predicting a probability): binary cross-entropy.
- Multi-class classification (predicting a class distribution): categorical cross-entropy.

The AI Calculator provides three standard losses in `src.operations.losses` and two advanced
losses in `src.operations.advanced`:

- `mse_loss` -- Mean Squared Error
- `mae_loss` -- Mean Absolute Error
- `cross_entropy_loss` -- Cross-Entropy (binary and multiclass)
- `huber_loss` -- Huber (robust regression)
- `hinge_loss` -- Hinge (SVM-style binary classification)

---

## Step-by-Step Instructions

### Step 1: Import the loss functions

```python
import numpy as np
from src.operations.losses import mse_loss, mae_loss, cross_entropy_loss
from src.operations.advanced import huber_loss
```

### Step 2: Set up regression data

For regression, both `y_true` and `y_pred` are arrays of real-valued numbers.

```python
y_true = np.array([3.0, 5.0, 2.5, 7.0, 4.0])
y_pred = np.array([2.8, 4.5, 3.0, 6.5, 4.2])
```

### Step 3: Compute MSE

Mean Squared Error averages the squared differences between predictions and targets. Squaring
penalizes large errors disproportionately, making MSE sensitive to outliers.

```python
mse = mse_loss(y_true, y_pred)
print(f"MSE: {mse:.4f}")
# MSE: 0.1780
```

A lower MSE is better. Because errors are squared, a single prediction off by 10 contributes
100 times as much as one off by 1. In datasets with frequent large errors (outliers), MSE can
be misleading as an optimization target.

Conceptually, the gradient of MSE with respect to predictions is:
  d(MSE)/d(y_pred) = 2 * (y_pred - y_true) / n

The gradient points in the direction of increasing loss. Gradient descent subtracts a fraction
of the gradient at each step to reduce the loss.

### Step 4: Compute MAE

Mean Absolute Error averages the absolute differences. It is more robust to outliers than MSE
because it does not square the errors.

```python
mae = mae_loss(y_true, y_pred)
print(f"MAE: {mae:.4f}")
# MAE: 0.3400
```

The gradient of MAE is the sign of the error (+1 or -1), which means the optimizer takes steps
of constant size regardless of error magnitude. This can make convergence slower near the optimum.

### Step 5: Compare MSE vs Huber on outlier data

Huber loss is a hybrid: it behaves like MSE for small errors (quadratic region) and like MAE for
large errors (linear region). The boundary is controlled by the `delta` parameter.

```python
# Add an outlier to the dataset
y_true_outlier = np.array([3.0, 5.0, 2.5, 7.0, 25.0])  # last value is an outlier
y_pred_outlier = np.array([2.8, 4.5, 3.0, 6.5,  4.2])

mse_clean = mse_loss(y_true, y_pred)
mse_outlier = mse_loss(y_true_outlier, y_pred_outlier)

huber_clean = huber_loss(y_true, y_pred, delta=1.0)
huber_outlier = huber_loss(y_true_outlier, y_pred_outlier, delta=1.0)

print(f"MSE (no outlier):    {mse_clean:.4f}")
print(f"MSE (with outlier):  {mse_outlier:.4f}")
print(f"Huber (no outlier):  {huber_clean:.4f}")
print(f"Huber (with outlier):{huber_outlier:.4f}")
```

You will observe that MSE inflates dramatically when the outlier is present, while Huber loss
increases much more moderately. When your dataset contains known outliers or heavy-tailed noise,
Huber loss is the better regression objective.

Selecting `delta`:
- Small delta (e.g., 0.5): transitions to linear behavior for even modest errors; very outlier-robust.
- Large delta (e.g., 5.0): behaves nearly like MSE unless errors are very large.

```python
for delta in [0.5, 1.0, 2.0, 5.0]:
    h = huber_loss(y_true_outlier, y_pred_outlier, delta=delta)
    print(f"  delta={delta:.1f}  Huber={h:.4f}")
```

### Step 6: Cross-entropy for classification tasks

Cross-entropy measures the dissimilarity between the predicted probability distribution and the
true distribution. It is the standard loss for classification.

For binary classification, `y_true` contains 0s and 1s; `y_pred` contains probabilities output
by a sigmoid activation.

```python
# Binary classification: 5 samples
y_true_bin = np.array([[1.0], [0.0], [1.0], [1.0], [0.0]])
y_pred_bin = np.array([[0.85], [0.10], [0.70], [0.60], [0.30]])

ce_binary = cross_entropy_loss(y_true_bin, y_pred_bin)
print(f"Binary cross-entropy: {ce_binary:.4f}")
```

For multi-class classification, `y_true` is a one-hot encoded matrix and `y_pred` contains
softmax probabilities.

```python
# Multi-class: 3 samples, 4 classes (one-hot encoded)
y_true_mc = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
], dtype=float)

y_pred_mc = np.array([
    [0.80, 0.10, 0.07, 0.03],
    [0.05, 0.75, 0.15, 0.05],
    [0.10, 0.20, 0.65, 0.05],
])

ce_mc = cross_entropy_loss(y_true_mc, y_pred_mc)
print(f"Multi-class cross-entropy: {ce_mc:.4f}")
```

A lower cross-entropy loss means the predicted probabilities are closer to the true labels. A
model predicting the correct class with probability 1.0 achieves a cross-entropy of 0. A uniform
random classifier on 4 classes would score approximately -log(0.25) = 1.386.

---

## Matching Loss to Task Type

| Task | Recommended Loss | Notes |
|---|---|---|
| Regression, clean data | MSE | Efficient gradient, assumes Gaussian noise |
| Regression, outlier data | Huber | Robust to large errors; tune delta |
| Regression, interpretable | MAE | Easier to interpret; less smooth gradient |
| Binary classification | cross_entropy_loss | y_pred must be sigmoid output in (0,1) |
| Multi-class classification | cross_entropy_loss | y_pred must be softmax output |
| SVM-style binary | hinge_loss | y_true must be {-1, +1}; from advanced module |

---

## What to Expect

- All loss functions return a scalar float. Lower values indicate better predictions.
- `cross_entropy_loss` clips predictions to [1e-7, 1-1e-7] internally to prevent log(0).
  Do not pass raw logits (unbounded values); pass probabilities from sigmoid or softmax.
- `mse_loss` and `mae_loss` accept any shape as long as `y_true` and `y_pred` have the same shape.
- `huber_loss` is always between 0 and MAE (when delta is large it approaches MSE/2).

---

## Troubleshooting

**cross_entropy_loss returns very large values (e.g., > 10)**

Your predicted probabilities are very close to 0 for the true class. This usually means the model
is confidently wrong. Common causes: the model is early in training, or the sigmoid/softmax output
is not being applied before computing cross-entropy.

```python
# Wrong: passing logits directly
raw_logit = np.array([[2.5], [-1.0], [0.3]])
# Correct: apply sigmoid first for binary classification
from src.operations.activations import sigmoid
probs = sigmoid(raw_logit)
loss = cross_entropy_loss(y_true_bin, probs)
```

**MSE is growing during training instead of decreasing**

The learning rate is likely too large. Reduce it by an order of magnitude and monitor loss again.
Also confirm that gradients are being computed on `y_pred - y_true` (not the reverse sign).

**huber_loss does not seem more robust than mse_loss**

Check the `delta` parameter. If `delta` is very large, Huber loss behaves like MSE. Set delta
to a value close to the typical non-outlier error magnitude in your data.

---

## Next Steps / Related Workflows

- Use these losses as part of a complete forward pass and training loop: see `model_training_pipeline.md`.
- Understand the activation functions that produce the predictions fed to loss functions: see `activation_functions.md`.
- For regression problems requiring matrix operations on predictions: see `matrix_operations.md`.
