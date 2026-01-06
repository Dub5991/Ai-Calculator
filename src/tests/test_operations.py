"""Tests for operations module"""
import numpy as np
import pytest
from src.operations import (
    # Linear operations
    add_matrices, subtract_matrices, multiply_matrices, divide_matrices,
    transpose, matmul_batch,
    # Activation functions
    relu, leaky_relu, sigmoid, tanh_activation, softmax,
    # Loss functions
    mse_loss, mae_loss, cross_entropy_loss,
    # Utilities
    normalize, standardize, clip, argmax
)


class TestLinearOperations:
    """Test linear algebra operations"""
    
    def test_add_matrices(self):
        A = [[1, 2], [3, 4]]
        B = [[5, 6], [7, 8]]
        result = add_matrices(A, B)
        expected = np.array([[6, 8], [10, 12]])
        np.testing.assert_array_equal(result, expected)
    
    def test_add_matrices_broadcast(self):
        A = [[1, 2], [3, 4]]
        B = 5
        result = add_matrices(A, B)
        expected = np.array([[6, 7], [8, 9]])
        np.testing.assert_array_equal(result, expected)
    
    def test_subtract_matrices(self):
        A = [[5, 6], [7, 8]]
        B = [[1, 2], [3, 4]]
        result = subtract_matrices(A, B)
        expected = np.array([[4, 4], [4, 4]])
        np.testing.assert_array_equal(result, expected)
    
    def test_multiply_matrices(self):
        A = [[1, 2], [3, 4]]
        B = [[5, 6], [7, 8]]
        result = multiply_matrices(A, B)
        expected = np.array([[19, 22], [43, 50]])
        np.testing.assert_array_equal(result, expected)
    
    def test_divide_matrices(self):
        A = [[10, 20], [30, 40]]
        B = [[2, 4], [5, 8]]
        result = divide_matrices(A, B)
        expected = np.array([[5., 5.], [6., 5.]])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_divide_by_zero_protection(self):
        A = [[10, 20], [30, 40]]
        B = [[2, 0], [0, 8]]
        result = divide_matrices(A, B)
        assert np.isfinite(result[0, 0])  # Valid divisions are finite
    
    def test_transpose_2d(self):
        A = [[1, 2, 3], [4, 5, 6]]
        result = transpose(A)
        expected = np.array([[1, 4], [2, 5], [3, 6]])
        np.testing.assert_array_equal(result, expected)
    
    def test_transpose_1d(self):
        A = [1, 2, 3]
        result = transpose(A)
        expected = np.array([[1], [2], [3]])
        np.testing.assert_array_equal(result, expected)
    
    def test_matmul_batch(self):
        A = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        B = np.array([[[9, 10], [11, 12]], [[13, 14], [15, 16]]])
        result = matmul_batch(A, B)
        assert result.shape == (2, 2, 2)
        assert result[0, 0, 0] == 31  # 1*9 + 2*11


class TestActivationFunctions:
    """Test activation functions"""
    
    def test_relu_positive(self):
        X = [[1, 2, 3]]
        result = relu(X)
        expected = np.array([[1, 2, 3]])
        np.testing.assert_array_equal(result, expected)
    
    def test_relu_negative(self):
        X = [[-1, -2, -3]]
        result = relu(X)
        expected = np.array([[0, 0, 0]])
        np.testing.assert_array_equal(result, expected)
    
    def test_relu_mixed(self):
        X = [[-2, -1, 0, 1, 2]]
        result = relu(X)
        expected = np.array([[0, 0, 0, 1, 2]])
        np.testing.assert_array_equal(result, expected)
    
    def test_leaky_relu(self):
        X = [[-2, -1, 0, 1, 2]]
        result = leaky_relu(X, alpha=0.1)
        expected = np.array([[-0.2, -0.1, 0, 1, 2]])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_sigmoid_bounds(self):
        X = [[0]]
        result = sigmoid(X)
        assert 0 < result[0, 0] < 1
        assert np.isclose(result[0, 0], 0.5)
    
    def test_sigmoid_extreme_positive(self):
        X = [[100]]
        result = sigmoid(X)
        assert result[0, 0] < 1.0
        assert result[0, 0] > 0.99
    
    def test_sigmoid_extreme_negative(self):
        X = [[-100]]
        result = sigmoid(X)
        assert result[0, 0] > 0.0
        assert result[0, 0] < 0.01
    
    def test_tanh_bounds(self):
        X = [[0]]
        result = tanh_activation(X)
        assert -1 <= result[0, 0] <= 1
        assert np.isclose(result[0, 0], 0)
    
    def test_softmax_sum_to_one(self):
        X = [[1, 2, 3]]
        result = softmax(X)
        assert np.isclose(np.sum(result), 1.0)
    
    def test_softmax_valid_range(self):
        X = [[1, 2, 3]]
        result = softmax(X)
        assert np.all(result >= 0)
        assert np.all(result <= 1)
    
    def test_softmax_preserves_order(self):
        X = [[1, 3, 2]]
        result = softmax(X)
        # 3 is max, so softmax[0, 1] should be largest
        assert result[0, 1] > result[0, 2] > result[0, 0]


class TestLossFunctions:
    """Test loss functions"""
    
    def test_mse_loss_perfect_prediction(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[1, 0], [0, 1]])
        result = mse_loss(y_true, y_pred)
        assert result == 0
    
    def test_mse_loss_simple(self):
        y_true = np.array([[1, 0]])
        y_pred = np.array([[0.5, 0.5]])
        result = mse_loss(y_true, y_pred)
        expected = (0.5**2 + 0.5**2) / 2
        assert np.isclose(result, expected)
    
    def test_mae_loss_perfect_prediction(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[1, 0], [0, 1]])
        result = mae_loss(y_true, y_pred)
        assert result == 0
    
    def test_mae_loss_simple(self):
        y_true = np.array([[1, 0]])
        y_pred = np.array([[0, 1]])
        result = mae_loss(y_true, y_pred)
        expected = (1 + 1) / 2
        assert np.isclose(result, expected)
    
    def test_cross_entropy_perfect_prediction(self):
        y_true = np.array([[1, 0, 0], [0, 1, 0]])
        y_pred = np.array([[0.99, 0.005, 0.005], [0.005, 0.99, 0.005]])
        result = cross_entropy_loss(y_true, y_pred)
        assert result < 0.05  # Should be very small
    
    def test_cross_entropy_worst_prediction(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[0.01, 0.99], [0.99, 0.01]])
        result_bad = cross_entropy_loss(y_true, y_pred)
        
        y_pred_good = np.array([[0.99, 0.01], [0.01, 0.99]])
        result_good = cross_entropy_loss(y_true, y_pred_good)
        
        assert result_bad > result_good


class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_normalize_standard(self):
        X = np.array([[1, 2, 3], [4, 5, 6]])
        result = normalize(X)
        # Check range is [0, 1]
        assert np.all(result >= 0)
        assert np.all(result <= 1)
        # Check min is 0 and max is 1
        assert np.isclose(result.min(), 0)
        assert np.isclose(result.max(), 1)
    
    def test_normalize_single_value(self):
        X = np.array([[5, 5, 5]])
        result = normalize(X)
        # All same values should normalize to 0
        np.testing.assert_array_equal(result, [[0, 0, 0]])
    
    def test_standardize_mean_zero(self):
        X = np.array([[1, 2, 3], [4, 5, 6]])
        result = standardize(X)
        # Mean should be close to 0
        assert np.isclose(result.mean(), 0, atol=1e-10)
    
    def test_standardize_std_one(self):
        X = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
        result = standardize(X)
        # Std should be close to 1
        assert np.isclose(result.std(), 1, atol=1e-10)
    
    def test_clip_within_bounds(self):
        X = np.array([[-1, 0, 1, 2, 3]])
        result = clip(X, min_val=0, max_val=2)
        expected = np.array([[0, 0, 1, 2, 2]])
        np.testing.assert_array_equal(result, expected)
    
    def test_clip_no_change(self):
        X = np.array([[0.5, 1, 1.5]])
        result = clip(X, min_val=0, max_val=2)
        np.testing.assert_array_equal(result, X)
    
    def test_argmax_2d(self):
        X = np.array([[1, 3, 2], [4, 1, 2]])
        result = argmax(X)
        expected = np.array([[1], [0]])
        np.testing.assert_array_equal(result, expected)
    
    def test_argmax_1d(self):
        X = np.array([1, 3, 2])
        result = argmax(X)
        assert result == 1


class TestEdgeCases:
    """Test edge cases and error handling"""
    
    def test_empty_array(self):
        with pytest.raises((ValueError, IndexError)):
            relu([])
    
    def test_nan_handling(self):
        X = np.array([[1, np.nan, 3]])
        result = relu(X)
        assert np.isnan(result[0, 1])
    
    def test_large_matrices(self):
        A = np.random.randn(100, 100)
        B = np.random.randn(100, 100)
        result = add_matrices(A, B)
        assert result.shape == (100, 100)
    
    def test_dimension_consistency(self):
        A = [[1, 2, 3]]
        B = [[4, 5]]
        with pytest.raises(ValueError):
            add_matrices(A, B)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
