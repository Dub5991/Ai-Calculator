"""Example 02: Activation Functions.

Applies all 10 activation functions to the same input vector and prints a
comparison table. Also computes values across the range [-5, 5] in CSV format.
"""

import numpy as np
from src.operations.activations import relu, leaky_relu, sigmoid, tanh_activation, softmax
from src.operations.advanced import gelu, swish, elu, selu, mish


def main() -> None:
    """Run activation function comparison demonstrations."""
    print("Activation Function Comparison")
    print("=" * 50)

    # Single input vector for comparison
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print(f"\nInput: {x}")

    print("\nComparison Table")
    print(f"{'Function':<14}", end="")
    for v in x:
        print(f"{v:>10.1f}", end="")
    print()
    print("-" * 64)

    activations = [
        ("ReLU", relu),
        ("Leaky ReLU", leaky_relu),
        ("Sigmoid", sigmoid),
        ("Tanh", tanh_activation),
        ("GELU", gelu),
        ("Swish", swish),
        ("ELU", elu),
        ("SELU", selu),
        ("Mish", mish),
    ]

    for name, fn in activations:
        result = fn(x)
        print(f"{name:<14}", end="")
        for v in result:
            print(f"{v:>10.4f}", end="")
        print()

    # Softmax applied to full vector
    sm = softmax(x.reshape(1, -1))[0]
    print(f"{'Softmax':<14}", end="")
    for v in sm:
        print(f"{v:>10.4f}", end="")
    print()

    # CSV output for range [-5, 5]
    print("\n--- CSV Output: values over range [-5, 5] ---")
    x_range = np.linspace(-5.0, 5.0, 21)
    headers = ["x", "relu", "leaky_relu", "sigmoid", "tanh", "gelu", "swish", "elu", "selu", "mish"]
    print(",".join(headers))

    for val in x_range:
        xi = np.array([val])
        row = [
            f"{val:.2f}",
            f"{relu(xi)[0]:.4f}",
            f"{leaky_relu(xi)[0]:.4f}",
            f"{sigmoid(xi)[0]:.4f}",
            f"{tanh_activation(xi)[0]:.4f}",
            f"{gelu(xi)[0]:.4f}",
            f"{swish(xi)[0]:.4f}",
            f"{elu(xi)[0]:.4f}",
            f"{selu(xi)[0]:.4f}",
            f"{mish(xi)[0]:.4f}",
        ]
        print(",".join(row))

    print("\nExample 02 complete.")


if __name__ == "__main__":
    main()
