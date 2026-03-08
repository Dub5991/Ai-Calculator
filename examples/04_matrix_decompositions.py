"""Example 04: Matrix Decompositions.

Demonstrates SVD, eigenvalue decomposition, QR decomposition, and Cholesky
decomposition, verifying mathematical properties of each.
"""

import numpy as np
from src.operations.advanced import (
    svd,
    svd_reconstruct,
    eigenvalues,
    eigenvectors,
    qr_decomposition,
    cholesky,
    frobenius_norm,
)


def main() -> None:
    """Run matrix decomposition demonstrations."""
    print("Matrix Decompositions")
    print("=" * 50)

    # --- SVD ---
    print("\nSVD (Singular Value Decomposition)")
    print("-" * 35)
    A = np.array([[4.0, 3.0, 1.0],
                  [6.0, 3.0, 2.0],
                  [1.0, 5.0, 4.0]])
    print(f"Original A (shape {A.shape}):")
    print(A)

    U, S, Vt = svd(A)
    print(f"\nU shape: {U.shape}")
    print(f"S (singular values): {S}")
    print(f"Vt shape: {Vt.shape}")

    A_reconstructed = svd_reconstruct(U, S, Vt)
    error = frobenius_norm(A - A_reconstructed)
    print(f"\nReconstructed A:")
    print(A_reconstructed)
    print(f"Reconstruction error (Frobenius): {error:.2e}")

    # Low-rank approximation using top-1 singular value
    U1, S1, Vt1 = U[:, :1], S[:1], Vt[:1, :]
    A_approx = svd_reconstruct(U1, S1, Vt1)
    error_approx = frobenius_norm(A - A_approx)
    print(f"\nRank-1 approximation (keeping 1 singular value):")
    print(A_approx.round(4))
    print(f"Approximation error: {error_approx:.4f}")

    # --- Eigenvalues ---
    print("\nEigenvalue Decomposition")
    print("-" * 35)
    B = np.array([[3.0, 1.0],
                  [0.0, 2.0]])
    print(f"Matrix B:")
    print(B)

    vals, vecs = eigenvectors(B)
    print(f"\nEigenvalues: {vals}")
    print(f"Eigenvectors (columns):")
    print(vecs)

    # Verify: A @ v == lambda * v
    print("\nVerification (A @ v should equal lambda * v):")
    for i in range(len(vals)):
        lhs = B @ vecs[:, i]
        rhs = vals[i] * vecs[:, i]
        match = np.allclose(lhs, rhs, atol=1e-10)
        print(f"  Eigenvector {i+1}: {'OK' if match else 'MISMATCH'}")

    # --- QR Decomposition ---
    print("\nQR Decomposition")
    print("-" * 35)
    C = np.array([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 6.0]])
    print(f"Matrix C (shape {C.shape}):")
    print(C)

    Q, R = qr_decomposition(C)
    print(f"\nQ (shape {Q.shape}):")
    print(Q.round(4))
    print(f"\nR (shape {R.shape}):")
    print(R.round(4))

    qr_error = frobenius_norm(C - Q @ R)
    orth_error = frobenius_norm(Q.T @ Q - np.eye(Q.shape[1]))
    print(f"\nReconstruction error Q@R - C: {qr_error:.2e}")
    print(f"Orthogonality error Q^T@Q - I: {orth_error:.2e}")

    # --- Cholesky ---
    print("\nCholesky Decomposition")
    print("-" * 35)
    # Must be symmetric positive-definite
    spd = np.array([[4.0, 2.0],
                    [2.0, 3.0]])
    print(f"SPD matrix:")
    print(spd)

    L = cholesky(spd)
    print(f"\nL (lower triangular):")
    print(L.round(4))

    chol_error = frobenius_norm(L @ L.T - spd)
    print(f"Reconstruction error L@L^T - A: {chol_error:.2e}")

    print("\nExample 04 complete.")


if __name__ == "__main__":
    main()
