# Examples

This directory contains annotated example scripts demonstrating the AI Calculation Engine.

## Running Examples

Run any example from the project root directory:

```bash
python examples/01_basic_matrix_ops.py
```

## Index

| File | Description | Difficulty |
|------|-------------|------------|
| 01_basic_matrix_ops.py | Basic matrix operations: add, subtract, multiply, transpose | Beginner |
| 02_activation_functions.py | Compare all 10 activation functions on the same input | Beginner |
| 03_loss_functions.py | Compare all loss functions on the same prediction/target pair | Beginner |
| 04_matrix_decompositions.py | SVD, eigenvalues, QR, Cholesky decompositions with verification | Intermediate |
| 05_solving_linear_systems.py | Solve 2x2 and 3x3 systems, compare exact solve vs least squares | Intermediate |
| 06_pca_dimensionality_reduction.py | PCA on correlated 2D data, explained variance analysis | Intermediate |
| 07_neural_network_forward_pass.py | Simulate a 3-layer forward pass with activations and cross-entropy | Advanced |
| 08_model_training_simulation.py | Synthetic regression with normalization and gradient descent step | Advanced |

## Prerequisites

- Python 3.8+
- numpy (install via: pip install numpy)
- Run from the project root directory so imports resolve correctly
