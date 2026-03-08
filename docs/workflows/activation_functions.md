# Activation Functions Workflow

## Prerequisites

- Python 3.10 or later installed.
- The AI Calculator package installed: `pip install -e .` from the project root.
- Familiarity with matrix operations (see `matrix_operations.md`).
- Basic understanding of what a neural network layer computes: a linear transformation followed
  by a nonlinear activation.

---

## Background

Activation functions introduce nonlinearity into neural network computations. Without them, stacking
linear layers produces another linear transformation and the network cannot learn complex mappings.
Each activation function has a different shape, gradient behavior, and appropriate use case.

The AI Calculator provides two sets of activations:

- Standard activations in `src.operations.activations`: `relu`, `leaky_relu`, `sigmoid`, `tanh_activation`, `softmax`
- Advanced activations in `src.operations.advanced`: `gelu`, `swish`, `elu`, `selu`, `mish`

---

## Step-by-Step Instructions

### Step 1: Import the activation functions

```python
import numpy as np
from src.operations.activations import relu, sigmoid, softmax
from src.operations.advanced import gelu
```

### Step 2: Prepare a representative input

Use a range of values covering negative, near-zero, and positive regions. This makes it easy to
compare activations visually and understand their behavior across the full input range.

```python
x = np.array([[-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0]])
print("Input:", x)
# Input: [[-3.  -1.5 -0.5  0.   0.5  1.5  3. ]]
```

### Step 3: Apply ReLU

ReLU (Rectified Linear Unit) clips all negative values to zero and passes positive values through
unchanged. It is the most commonly used hidden-layer activation in deep learning due to its
computational simplicity and effectiveness at reducing the vanishing gradient problem in deeper
networks.

```python
out_relu = relu(x)
print("ReLU:", out_relu)
# ReLU: [[0.  0.  0.  0.  0.5 1.5 3. ]]
```

ReLU outputs are always non-negative. The output range is [0, infinity). Neurons that consistently
receive negative pre-activations stop producing gradients -- this is known as the "dying ReLU"
problem.

### Step 4: Apply sigmoid

Sigmoid squashes all inputs into the range (0, 1). It is differentiable everywhere and was the
dominant hidden-layer activation before ReLU became popular.

```python
out_sigmoid = sigmoid(x)
print("Sigmoid:", np.round(out_sigmoid, 4))
# Sigmoid: [[0.0474 0.1824 0.3775 0.5    0.6225 0.8176 0.9526]]
```

Because sigmoid saturates near 0 and 1 for large magnitude inputs, gradients in those regions
approach zero. In deep networks, repeated multiplication of near-zero gradients causes the
vanishing gradient problem, making learning slow or impossible in early layers. For hidden layers,
ReLU or GELU are generally preferred. Sigmoid remains appropriate for binary classification output
layers where you need a probability.

### Step 5: Apply softmax for multi-class output layers

Softmax converts a vector of raw scores into a probability distribution. The outputs sum to 1.0
and each value is in (0, 1). It is the standard activation for the final layer of a multi-class
classifier.

Softmax expects a 2D input where each row is one sample.

```python
# Three samples with three class scores each
logits = np.array([
    [2.0, 1.0, 0.1],
    [0.5, 2.5, 1.0],
    [1.0, 1.0, 1.0],
])

probs = softmax(logits)
print("Softmax probabilities:")
print(np.round(probs, 4))
# [[0.6590 0.2424 0.0986]
#  [0.1142 0.7750 0.1108]
#  [0.3333 0.3333 0.3333]]

print("Row sums:", np.round(probs.sum(axis=1), 6))
# Row sums: [1. 1. 1.]
```

The third sample has identical logits, so softmax assigns equal probability to all three classes.
The first sample has a dominant first logit, so the model predicts class 0 with 65.9% confidence.

### Step 6: Apply GELU for transformer-style architectures

GELU (Gaussian Error Linear Unit) is the activation used in modern transformer models (BERT, GPT).
It is a smooth approximation that weights each input by the probability that it is positive under
a Gaussian distribution.

```python
out_gelu = gelu(x)
print("GELU:", np.round(out_gelu, 4))
# GELU: [[-0.0036 -0.1101 -0.1543  0.      0.3457  1.3899  2.9964]]
```

Unlike ReLU, GELU is not exactly zero for small negative inputs -- it provides a small negative
gradient there. This can help optimization avoid the dying neuron problem. For hidden layers in
attention-based models, GELU is generally preferred.

### Step 7: Compare activations on the same input

```python
print("Input         :", np.round(x, 2))
print("ReLU          :", np.round(relu(x), 4))
print("Sigmoid       :", np.round(sigmoid(x), 4))
print("GELU          :", np.round(gelu(x), 4))
```

Key observations:
- ReLU is zero for all inputs <= 0; it is the most "sparse" activation.
- Sigmoid compresses the range; large magnitude inputs saturate near 0 or 1.
- GELU is negative for mildly negative inputs, smoothly transitioning to zero near -0.5.

---

## Choosing an Activation for Output Layers

The output layer activation depends on the task:

| Task | Output Activation | Reason |
|---|---|---|
| Binary classification | sigmoid | Maps logit to probability in (0, 1) |
| Multi-class classification | softmax | Produces normalized probability distribution |
| Regression | None (identity) | Output can be any real number |
| Multi-label classification | sigmoid per unit | Each class is independent, each needs a probability |
| Bounded regression [0,1] | sigmoid | If targets are naturally bounded |

```python
# Binary classification output example
raw_score = np.array([[0.75]])
prob = sigmoid(raw_score)
print(f"Predicted probability: {prob[0,0]:.4f}")
# Predicted probability: 0.6792

# Multi-class output example
class_scores = np.array([[1.2, 0.4, -0.8]])
class_probs = softmax(class_scores)
predicted_class = np.argmax(class_probs, axis=1)
print(f"Class probabilities: {np.round(class_probs, 4)}")
print(f"Predicted class: {predicted_class[0]}")
```

---

## What to Expect

- `relu(x)` always returns values >= 0. Output shape equals input shape.
- `sigmoid(x)` always returns values in (0, 1) exclusive. Outputs near 0 or 1 indicate saturation.
- `softmax(x)` returns values in (0, 1) with each row summing to 1.0. Requires 2D input (batch, classes).
- `gelu(x)` can return small negative values for inputs around -0.5 to 0. Output shape equals input shape.

---

## Troubleshooting

**softmax returns NaN or produces uniform probabilities unexpectedly**

This happens when all logits are very large (overflow) or when the input has only one class. The
implementation subtracts the row maximum before exponentiating, which prevents overflow. If you
still see NaN, check for NaN in your input:

```python
assert not np.any(np.isnan(logits)), "Logits contain NaN values"
```

**sigmoid is always close to 0 or 1**

Your pre-activation values are too large. Normalize or clip inputs before applying sigmoid:

```python
from src.operations.utils import standardize
x_norm = standardize(raw_input)
out = sigmoid(x_norm)
```

**ReLU output is all zeros (dying neurons)**

Pre-activation values are all negative. Common causes: weight initialization is too negative, or
learning rate is too large causing weights to collapse. Consider using `leaky_relu` from
`src.operations.activations` which passes a small fraction (default 0.01) of the negative value:

```python
from src.operations.activations import leaky_relu
out = leaky_relu(x, alpha=0.01)
```

---

## Next Steps / Related Workflows

- Combine activations with a loss function in a forward pass: see `loss_functions.md`.
- Build a full training loop using activations as intermediate layers: see `model_training_pipeline.md`.
- Learn how matrix operations feed into activation inputs: see `matrix_operations.md`.
