"""Example 03: Loss Functions.

Compares all 6 loss functions on the same prediction/target pair.
Also shows how Huber loss behaves differently from MSE on outlier data.
"""

import numpy as np
from src.operations.losses import mse_loss, mae_loss, cross_entropy_loss
from src.operations.advanced import huber_loss, hinge_loss, kl_divergence


def main() -> None:
    """Run loss function comparison demonstrations."""
    print("Loss Function Comparison")
    print("=" * 50)

    # Regression scenario: predictions vs targets
    y_true_reg = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred_reg = np.array([1.1, 1.9, 3.2, 3.8, 5.1])

    print("\nRegression scenario")
    print(f"y_true: {y_true_reg}")
    print(f"y_pred: {y_pred_reg}")
    print(f"  MSE:        {mse_loss(y_true_reg, y_pred_reg):.6f}")
    print(f"  MAE:        {mae_loss(y_true_reg, y_pred_reg):.6f}")
    print(f"  Huber:      {huber_loss(y_true_reg, y_pred_reg):.6f}")

    # Classification scenario: probabilities
    y_true_cls = np.array([1.0, 0.0, 0.0])
    y_pred_cls = np.array([0.8, 0.1, 0.1])
    print("\nClassification scenario")
    print(f"y_true: {y_true_cls}")
    print(f"y_pred: {y_pred_cls}")
    print(f"  Cross-entropy: {cross_entropy_loss(y_true_cls, y_pred_cls):.6f}")
    print(f"  KL divergence: {kl_divergence(y_true_cls + 1e-10, y_pred_cls + 1e-10):.6f}")

    # Binary classification with hinge loss
    y_true_bin = np.array([1.0, -1.0, 1.0, -1.0])
    y_pred_bin = np.array([0.8, -0.9, 0.5, 0.2])
    print("\nBinary classification (hinge loss)")
    print(f"y_true: {y_true_bin}")
    print(f"y_pred: {y_pred_bin}")
    print(f"  Hinge loss: {hinge_loss(y_true_bin, y_pred_bin):.6f}")

    # MSE vs Huber on outlier data
    print("\n--- MSE vs Huber on Outlier Data ---")
    y_clean = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    y_with_outlier = np.array([0.1, 0.1, 0.1, 0.1, 10.0])  # last is outlier

    mse_clean = mse_loss(y_clean, y_with_outlier[:4].copy())
    mse_all = mse_loss(y_clean, y_with_outlier)
    huber_all = huber_loss(y_clean, y_with_outlier)

    print(f"Targets:        {y_clean}")
    print(f"Predictions:    {y_with_outlier}")
    print(f"  MSE (all):    {mse_all:.4f}  <- inflated by outlier")
    print(f"  Huber (all):  {huber_all:.4f}  <- more robust")
    print(f"  Ratio MSE/Huber: {mse_all / huber_all:.2f}x")

    print("\nExample 03 complete.")


if __name__ == "__main__":
    main()
