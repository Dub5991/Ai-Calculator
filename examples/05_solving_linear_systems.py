"""Example 05: Solving Linear Systems.

Demonstrates solving 2x2 and 3x3 linear systems using exact solve,
and compares to least squares on an overdetermined system.
"""

import numpy as np
from src.operations.advanced import solve_linear_system, least_squares


def print_system(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> None:
    """Print the system Ax=b and the solution."""
    residual = np.linalg.norm(A @ x - b)
    print(f"  Solution x: {x}")
    print(f"  Residual ||Ax - b||: {residual:.2e}")


def main() -> None:
    """Run linear system solving demonstrations."""
    print("Solving Linear Systems")
    print("=" * 50)

    # 2x2 system
    print("\n2x2 System: 2x + y = 11, 5x + 7y = 13")
    A2 = np.array([[2.0, 1.0],
                   [5.0, 7.0]])
    b2 = np.array([11.0, 13.0])
    x2 = solve_linear_system(A2, b2)
    print_system(A2, b2, x2)

    # 3x3 system
    print("\n3x3 System")
    A3 = np.array([[2.0, 1.0, -1.0],
                   [-3.0, -1.0, 2.0],
                   [-2.0, 1.0, 2.0]])
    b3 = np.array([8.0, -11.0, -3.0])
    x3 = solve_linear_system(A3, b3)
    print(f"  A:\n{A3}")
    print(f"  b: {b3}")
    print_system(A3, b3, x3)

    # Overdetermined system (more equations than unknowns)
    print("\nOverdetermined System (least squares)")
    # 4 equations, 2 unknowns
    A_over = np.array([[1.0, 1.0],
                       [1.0, 2.0],
                       [1.0, 3.0],
                       [1.0, 4.0]])
    b_over = np.array([6.0, 5.0, 7.0, 10.0])
    print(f"  A (4x2):\n{A_over}")
    print(f"  b: {b_over}")

    x_ls = least_squares(A_over, b_over)
    print(f"\nLeast-squares solution x: {x_ls}")
    residuals = A_over @ x_ls - b_over
    print(f"Residuals per equation: {residuals.round(4)}")
    print(f"Sum of squared residuals: {np.sum(residuals**2):.4f}")

    # Compare: exact solve would fail for overdetermined system
    print("\nExact solve requires square matrix - least squares handles rectangular.")

    print("\nExample 05 complete.")


if __name__ == "__main__":
    main()
