"""Example 06: PCA Dimensionality Reduction.

Generates synthetic 2D data with correlation, applies PCA to reduce to
1 component, and shows explained variance and reconstruction quality.
"""

import numpy as np
from src.operations.advanced import pca, covariance_matrix


def main() -> None:
    """Run PCA demonstration."""
    print("PCA Dimensionality Reduction")
    print("=" * 50)

    # Generate correlated 2D data (100 samples)
    np.random.seed(42)
    n_samples = 100
    # Create correlated features: x2 = 0.8*x1 + noise
    x1 = np.random.randn(n_samples)
    x2 = 0.8 * x1 + 0.3 * np.random.randn(n_samples)
    X = np.column_stack([x1, x2])

    print(f"\nData shape: {X.shape}")
    print(f"Feature means: [{np.mean(X[:, 0]):.4f}, {np.mean(X[:, 1]):.4f}]")
    print(f"Feature stds:  [{np.std(X[:, 0]):.4f}, {np.std(X[:, 1]):.4f}]")

    # Show correlation structure
    cov = covariance_matrix(X)
    print(f"\nCovariance matrix:")
    print(cov.round(4))

    # Apply PCA - reduce to 1 component
    print("\nApplying PCA (2D -> 1D)")
    transformed, components, evr = pca(X, n_components=1)

    print(f"\nPrincipal component direction: {components[0].round(4)}")
    print(f"Explained variance ratio: {evr[0]:.4f} ({evr[0]*100:.1f}%)")
    print(f"Transformed data shape: {transformed.shape}")
    print(f"Transformed data range: [{transformed.min():.4f}, {transformed.max():.4f}]")

    # Reconstruct data from 1 component
    X_centered = X - np.mean(X, axis=0)
    X_reconstructed = transformed @ components + np.mean(X, axis=0)
    reconstruction_error = np.mean((X - X_reconstructed) ** 2)
    print(f"\nReconstruction MSE (from 1 component): {reconstruction_error:.4f}")

    # Apply PCA with 2 components (should explain 100% of variance)
    _, _, evr_2 = pca(X, n_components=2)
    print(f"\nWith 2 components:")
    print(f"  Component 1 explains: {evr_2[0]*100:.1f}%")
    print(f"  Component 2 explains: {evr_2[1]*100:.1f}%")
    print(f"  Total explained: {sum(evr_2)*100:.1f}%")

    # First few rows comparison
    print("\nFirst 5 samples (original vs reconstructed):")
    print(f"{'Original X1':>12} {'Original X2':>12} {'Recon X1':>10} {'Recon X2':>10}")
    for i in range(5):
        print(f"{X[i,0]:>12.4f} {X[i,1]:>12.4f} {X_reconstructed[i,0]:>10.4f} {X_reconstructed[i,1]:>10.4f}")

    print("\nExample 06 complete.")


if __name__ == "__main__":
    main()
