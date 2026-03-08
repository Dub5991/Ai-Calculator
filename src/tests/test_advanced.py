"""Tests for src/operations/advanced.py.

Covers all functions: SVD, eigenvalues, eigenvectors, determinant, matrix_inverse,
matrix_rank, trace, frobenius_norm, qr_decomposition, cholesky, solve_linear_system,
least_squares, gelu, swish, elu, selu, mish, huber_loss, hinge_loss, kl_divergence,
covariance_matrix, correlation_matrix, pca.
"""

import numpy as np
import pytest

from src.operations.advanced import (
    svd,
    svd_reconstruct,
    qr_decomposition,
    cholesky,
    eigenvalues,
    eigenvectors,
    determinant,
    matrix_inverse,
    matrix_rank,
    trace,
    frobenius_norm,
    solve_linear_system,
    least_squares,
    gelu,
    swish,
    elu,
    selu,
    mish,
    huber_loss,
    hinge_loss,
    kl_divergence,
    covariance_matrix,
    correlation_matrix,
    pca,
)


# --- SVD ---

class TestSVD:
    def test_reconstruct_equals_original(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        U, S, Vt = svd(A)
        assert np.allclose(svd_reconstruct(U, S, Vt), A)

    def test_shapes_correct(self):
        A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        U, S, Vt = svd(A)
        m, n = A.shape
        k = min(m, n)
        assert U.shape == (m, k)
        assert S.shape == (k,)
        assert Vt.shape == (k, n)

    def test_non_2d_raises(self):
        with pytest.raises(ValueError):
            svd(np.array([1.0, 2.0, 3.0]))

    def test_singular_values_nonnegative(self):
        A = np.random.rand(4, 3)
        U, S, Vt = svd(A)
        assert np.all(S >= 0)


# --- Eigenvalues and Eigenvectors ---

class TestEigenvalues:
    def test_product_equals_determinant(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        vals = eigenvalues(A)
        det = determinant(A)
        assert np.isclose(np.prod(vals.real), det, atol=1e-8)

    def test_non_square_raises(self):
        with pytest.raises(ValueError):
            eigenvalues(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_non_2d_raises(self):
        with pytest.raises(ValueError):
            eigenvalues(np.array([1.0, 2.0]))

    def test_symmetric_matrix_real_eigenvalues(self):
        A = np.array([[4.0, 2.0], [2.0, 3.0]])
        vals = eigenvalues(A)
        assert np.allclose(vals.imag, 0.0, atol=1e-10)


class TestEigenvectors:
    def test_shape_matches_input(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        vals, vecs = eigenvectors(A)
        assert vecs.shape == A.shape

    def test_non_square_raises(self):
        with pytest.raises(ValueError):
            eigenvectors(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_av_equals_lambda_v(self):
        A = np.array([[3.0, 1.0], [0.0, 2.0]])
        vals, vecs = eigenvectors(A)
        for i in range(len(vals)):
            lhs = A @ vecs[:, i]
            rhs = vals[i] * vecs[:, i]
            assert np.allclose(lhs, rhs, atol=1e-10)


# --- Determinant ---

class TestDeterminant:
    def test_known_value(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        assert np.isclose(determinant(A), -6.0)

    def test_identity_determinant_is_one(self):
        I = np.eye(3)
        assert np.isclose(determinant(I), 1.0)

    def test_singular_matrix_determinant_near_zero(self):
        A = np.array([[1.0, 2.0], [2.0, 4.0]])
        assert np.isclose(determinant(A), 0.0, atol=1e-10)


# --- Matrix Inverse ---

class TestMatrixInverse:
    def test_a_times_inv_is_identity(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        assert np.allclose(A @ matrix_inverse(A), np.eye(2), atol=1e-10)

    def test_singular_matrix_raises(self):
        A = np.array([[1.0, 2.0], [2.0, 4.0]])
        with pytest.raises(ValueError, match="singular"):
            matrix_inverse(A)


# --- Matrix Rank ---

class TestMatrixRank:
    def test_full_rank(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        assert matrix_rank(A) == 2

    def test_rank_deficient(self):
        A = np.array([[1.0, 2.0], [2.0, 4.0]])
        assert matrix_rank(A) == 1


# --- Trace ---

class TestTrace:
    def test_known_value(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        assert np.isclose(trace(A), 7.0)

    def test_identity_trace_equals_n(self):
        I = np.eye(4)
        assert np.isclose(trace(I), 4.0)


# --- Frobenius Norm ---

class TestFrobeniusNorm:
    def test_known_value(self):
        A = np.array([[3.0, 4.0], [0.0, 0.0]])
        assert np.isclose(frobenius_norm(A), 5.0)

    def test_identity_norm(self):
        I = np.eye(3)
        assert np.isclose(frobenius_norm(I), np.sqrt(3.0))


# --- QR Decomposition ---

class TestQRDecomposition:
    def test_q_times_r_equals_original(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        Q, R = qr_decomposition(A)
        assert np.allclose(Q @ R, A, atol=1e-10)

    def test_q_is_orthogonal(self):
        A = np.array([[4.0, 3.0], [6.0, 3.0]])
        Q, R = qr_decomposition(A)
        assert np.allclose(Q @ Q.T, np.eye(Q.shape[0]), atol=1e-10)

    def test_rectangular_matrix(self):
        A = np.random.rand(4, 3)
        Q, R = qr_decomposition(A)
        assert np.allclose(Q @ R, A, atol=1e-10)


# --- Cholesky ---

class TestCholesky:
    def test_l_times_lt_equals_original(self):
        spd = np.array([[4.0, 2.0], [2.0, 3.0]])
        L = cholesky(spd)
        assert np.allclose(L @ L.T, spd, atol=1e-10)

    def test_non_positive_definite_raises(self):
        A = np.array([[1.0, 2.0], [2.0, 1.0]])
        with pytest.raises(ValueError):
            cholesky(A)

    def test_l_is_lower_triangular(self):
        spd = np.array([[4.0, 2.0], [2.0, 3.0]])
        L = cholesky(spd)
        assert np.allclose(np.triu(L, k=1), 0.0, atol=1e-10)


# --- Solve Linear System ---

class TestSolveLinearSystem:
    def test_solution_satisfies_ax_equals_b(self):
        A = np.array([[2.0, 1.0], [5.0, 7.0]])
        b = np.array([11.0, 13.0])
        x = solve_linear_system(A, b)
        assert np.allclose(A @ x, b, atol=1e-10)

    def test_3x3_system(self):
        A = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]])
        b = np.array([1.0, 2.0, 3.0])
        x = solve_linear_system(A, b)
        assert np.allclose(A @ x, b, atol=1e-10)


# --- Least Squares ---

class TestLeastSquares:
    def test_output_shape_is_n_cols(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        b = np.array([1.0, 2.0, 3.0])
        x = least_squares(A, b)
        assert x.shape == (A.shape[1],)

    def test_exact_system(self):
        A = np.array([[2.0, 1.0], [5.0, 7.0]])
        b = np.array([11.0, 13.0])
        x = least_squares(A, b)
        assert np.allclose(A @ x, b, atol=1e-8)


# --- GELU ---

class TestGELU:
    def test_large_positive_close_to_input(self):
        x = np.array([10.0])
        assert np.allclose(gelu(x), x, atol=0.01)

    def test_large_negative_close_to_zero(self):
        x = np.array([-10.0])
        assert np.allclose(gelu(x), 0.0, atol=0.01)

    def test_output_shape_preserved(self):
        x = np.array([[-1.0, 0.0, 1.0]])
        assert gelu(x).shape == x.shape


# --- Swish ---

class TestSwish:
    def test_zero_input_gives_zero(self):
        assert np.isclose(swish(np.array([0.0]))[0], 0.0)

    def test_positive_stays_positive(self):
        x = np.array([1.0, 2.0, 3.0])
        assert np.all(swish(x) > 0)

    def test_output_shape_preserved(self):
        x = np.random.rand(3, 4)
        assert swish(x).shape == x.shape


# --- ELU ---

class TestELU:
    def test_positive_input_unchanged(self):
        x = np.array([1.0, 2.0, 3.0])
        assert np.allclose(elu(x), x)

    def test_negative_input_less_than_zero(self):
        x = np.array([-1.0, -2.0])
        result = elu(x)
        assert np.all(result < 0)

    def test_zero_input_gives_zero(self):
        assert np.isclose(elu(np.array([0.0]))[0], 0.0)


# --- SELU ---

class TestSELU:
    def test_positive_input_gives_positive_output(self):
        x = np.array([1.0, 2.0, 3.0])
        assert np.all(selu(x) > 0)

    def test_zero_gives_zero(self):
        assert np.isclose(selu(np.array([0.0]))[0], 0.0)

    def test_scale_applied_to_positive(self):
        scale = 1.0507009873554805
        x = np.array([2.0])
        assert np.isclose(selu(x)[0], scale * 2.0)


# --- Mish ---

class TestMish:
    def test_zero_input_gives_zero(self):
        assert np.isclose(mish(np.array([0.0]))[0], 0.0)

    def test_output_shape_preserved(self):
        x = np.random.rand(3, 4)
        assert mish(x).shape == x.shape

    def test_large_positive_close_to_input(self):
        x = np.array([10.0])
        assert np.allclose(mish(x), x, atol=0.1)


# --- Huber Loss ---

class TestHuberLoss:
    def test_small_error_quadratic(self):
        y_true = np.array([0.0])
        y_pred = np.array([0.5])
        huber = huber_loss(y_true, y_pred, delta=1.0)
        # For |error| = 0.5 <= delta=1.0, huber = 0.5 * error^2 = 0.5 * 0.25 = 0.125
        assert np.isclose(huber, 0.125)

    def test_more_robust_to_outliers_than_mse(self):
        y_true = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        y_pred = np.array([0.1, 0.1, 0.1, 0.1, 10.0])
        h = huber_loss(y_true, y_pred)
        mse = float(np.mean((y_true - y_pred) ** 2))
        assert h < mse

    def test_perfect_prediction_zero_loss(self):
        y = np.array([1.0, 2.0, 3.0])
        assert np.isclose(huber_loss(y, y), 0.0)


# --- Hinge Loss ---

class TestHingeLoss:
    def test_perfect_predictions_give_zero(self):
        y_true = np.array([1.0, -1.0, 1.0])
        y_pred = np.array([2.0, -2.0, 2.0])
        assert np.isclose(hinge_loss(y_true, y_pred), 0.0)

    def test_wrong_predictions_give_positive_loss(self):
        y_true = np.array([1.0, -1.0])
        y_pred = np.array([-1.0, 1.0])
        assert hinge_loss(y_true, y_pred) > 0.0

    def test_known_value(self):
        y_true = np.array([1.0])
        y_pred = np.array([0.0])
        assert np.isclose(hinge_loss(y_true, y_pred), 1.0)


# --- KL Divergence ---

class TestKLDivergence:
    def test_same_distribution_near_zero(self):
        p = np.array([0.5, 0.3, 0.2])
        assert np.isclose(kl_divergence(p, p), 0.0, atol=1e-8)

    def test_different_distributions_positive(self):
        p = np.array([0.9, 0.1])
        q = np.array([0.1, 0.9])
        assert kl_divergence(p, q) > 0.0

    def test_asymmetry(self):
        p = np.array([0.8, 0.2])
        q = np.array([0.5, 0.5])
        assert not np.isclose(kl_divergence(p, q), kl_divergence(q, p))


# --- Covariance Matrix ---

class TestCovarianceMatrix:
    def test_output_shape(self):
        X = np.random.rand(100, 4)
        cov = covariance_matrix(X)
        assert cov.shape == (4, 4)

    def test_diagonal_nonnegative(self):
        X = np.random.rand(50, 3)
        cov = covariance_matrix(X)
        assert np.all(np.diag(cov) >= 0)

    def test_symmetric(self):
        X = np.random.rand(50, 3)
        cov = covariance_matrix(X)
        assert np.allclose(cov, cov.T)


# --- Correlation Matrix ---

class TestCorrelationMatrix:
    def test_diagonal_all_ones(self):
        X = np.random.rand(100, 4)
        corr = correlation_matrix(X)
        assert np.allclose(np.diag(corr), 1.0, atol=1e-10)

    def test_values_in_range(self):
        X = np.random.rand(100, 4)
        corr = correlation_matrix(X)
        assert np.all(corr >= -1.0 - 1e-10)
        assert np.all(corr <= 1.0 + 1e-10)

    def test_output_shape(self):
        X = np.random.rand(100, 5)
        corr = correlation_matrix(X)
        assert corr.shape == (5, 5)


# --- PCA ---

class TestPCA:
    def test_transformed_shape(self):
        X = np.random.rand(50, 4)
        transformed, _, _ = pca(X, n_components=2)
        assert transformed.shape == (50, 2)

    def test_components_shape(self):
        X = np.random.rand(50, 4)
        _, components, _ = pca(X, n_components=2)
        assert components.shape == (2, 4)

    def test_explained_variance_ratio_sums_le_one(self):
        X = np.random.rand(50, 4)
        _, _, evr = pca(X, n_components=3)
        assert np.sum(evr) <= 1.0 + 1e-10

    def test_explained_variance_ratio_nonnegative(self):
        X = np.random.rand(50, 4)
        _, _, evr = pca(X, n_components=2)
        assert np.all(evr >= 0)
