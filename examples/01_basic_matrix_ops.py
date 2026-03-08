"""Example 01: Basic Matrix Operations.

Demonstrates adding, subtracting, multiplying, and transposing matrices
using the AI Calculation Engine. Also shows error handling for shape mismatches.
"""

import numpy as np
from src.operations.linear import (
    add_matrices,
    subtract_matrices,
    multiply_matrices,
    transpose,
)


def main() -> None:
    """Run basic matrix operation demonstrations."""
    print("Basic Matrix Operations")
    print("=" * 40)

    # Create two matrices
    A = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]], dtype=float)
    B = np.array([[7.0, 8.0, 9.0],
                  [10.0, 11.0, 12.0]], dtype=float)

    print(f"\nMatrix A (shape {A.shape}):")
    print(A)

    print(f"\nMatrix B (shape {B.shape}):")
    print(B)

    # Addition
    result_add = add_matrices(A, B)
    print(f"\nA + B (shape {result_add.shape}):")
    print(result_add)

    # Subtraction
    result_sub = subtract_matrices(A, B)
    print(f"\nA - B (shape {result_sub.shape}):")
    print(result_sub)

    # Transpose
    A_T = transpose(A)
    print(f"\nTranspose of A (shape {A_T.shape}):")
    print(A_T)

    # Matrix multiplication (requires compatible shapes)
    # A is (2,3), A_T is (3,2), so A @ A_T is (2,2)
    result_mul = multiply_matrices(A, A_T)
    print(f"\nA @ A^T (shape {result_mul.shape}):")
    print(result_mul)

    # Chaining operations: (A + B) transposed
    chain_result = transpose(add_matrices(A, B))
    print(f"\nTranspose of (A + B) (shape {chain_result.shape}):")
    print(chain_result)

    # Error handling for shape mismatch
    print("\n--- Error Handling ---")
    C = np.array([[1.0, 2.0],
                  [3.0, 4.0]], dtype=float)
    try:
        # A is (2,3), C is (2,2) - incompatible for multiplication
        multiply_matrices(A, C)
    except ValueError as e:
        print(f"Caught expected error for incompatible multiply: {e}")

    print("\nExample 01 complete.")


if __name__ == "__main__":
    main()
