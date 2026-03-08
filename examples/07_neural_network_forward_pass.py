"""Example 07: Neural Network Forward Pass.

Simulates a 3-layer neural network forward pass using only project functions.
Layer 1: matrix multiply + ReLU
Layer 2: matrix multiply + GELU
Output layer: matrix multiply + Softmax
Then computes cross-entropy loss.
"""

import numpy as np
from src.operations.linear import multiply_matrices
from src.operations.activations import relu, softmax
from src.operations.losses import cross_entropy_loss
from src.operations.advanced import gelu


def main() -> None:
    """Run neural network forward pass demonstration."""
    print("Neural Network Forward Pass")
    print("=" * 50)

    np.random.seed(0)

    # Network architecture: 4 -> 8 -> 6 -> 3
    input_size = 4
    hidden1_size = 8
    hidden2_size = 6
    output_size = 3
    batch_size = 2

    # Random input batch (batch_size, input_size)
    X = np.random.randn(batch_size, input_size).astype(float)
    print(f"\nInput X (shape {X.shape}):")
    print(X.round(4))

    # Initialize weights with small random values
    W1 = np.random.randn(input_size, hidden1_size) * 0.1
    W2 = np.random.randn(hidden1_size, hidden2_size) * 0.1
    W3 = np.random.randn(hidden2_size, output_size) * 0.1

    # Layer 1: Linear + ReLU
    Z1 = multiply_matrices(X, W1)         # (batch, hidden1)
    A1 = relu(Z1)                          # (batch, hidden1)
    print(f"\nLayer 1 (Linear + ReLU):")
    print(f"  Pre-activation Z1 shape: {Z1.shape}")
    print(f"  Post-activation A1 shape: {A1.shape}")
    print(f"  A1 values (first sample): {A1[0].round(4)}")
    print(f"  Non-zero activations: {np.sum(A1 > 0)} / {A1.size}")

    # Layer 2: Linear + GELU
    Z2 = multiply_matrices(A1, W2)         # (batch, hidden2)
    A2 = gelu(Z2)                          # (batch, hidden2)
    print(f"\nLayer 2 (Linear + GELU):")
    print(f"  Pre-activation Z2 shape: {Z2.shape}")
    print(f"  Post-activation A2 shape: {A2.shape}")
    print(f"  A2 values (first sample): {A2[0].round(4)}")

    # Output layer: Linear + Softmax
    Z3 = multiply_matrices(A2, W3)         # (batch, output)
    A3 = softmax(Z3)                       # (batch, output) - probabilities
    print(f"\nOutput Layer (Linear + Softmax):")
    print(f"  Logits Z3 shape: {Z3.shape}")
    print(f"  Probabilities A3 shape: {A3.shape}")
    print(f"  A3 (first sample, should sum to 1.0): {A3[0].round(4)}")
    print(f"  Sum check: {A3[0].sum():.6f}")
    print(f"  A3 (second sample): {A3[1].round(4)}")

    # Cross-entropy loss: assume class 0 is true for first sample, class 2 for second
    y_true_1 = np.array([1.0, 0.0, 0.0])
    y_true_2 = np.array([0.0, 0.0, 1.0])

    loss_1 = cross_entropy_loss(y_true_1, A3[0])
    loss_2 = cross_entropy_loss(y_true_2, A3[1])
    mean_loss = (loss_1 + loss_2) / 2

    print(f"\nCross-Entropy Loss:")
    print(f"  Sample 1 (true class 0): {loss_1:.4f}")
    print(f"  Sample 2 (true class 2): {loss_2:.4f}")
    print(f"  Mean batch loss: {mean_loss:.4f}")

    print("\nExample 07 complete.")


if __name__ == "__main__":
    main()
