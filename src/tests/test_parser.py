"""Tests for parser module"""
import numpy as np
import pytest
from src.parser import parse_matrix_input, format_matrix


class TestMatrixParsing:
    """Test matrix parsing functionality"""
    
    def test_parse_2x2_matrix(self):
        """Test parsing a 2x2 matrix"""
        input_str = "1 2; 3 4"
        result = parse_matrix_input(input_str)
        expected = np.array([[1, 2], [3, 4]])
        np.testing.assert_array_equal(result, expected)
    
    def test_parse_1x3_matrix(self):
        """Test parsing a 1x3 matrix"""
        input_str = "1 2 3"
        result = parse_matrix_input(input_str)
        expected = np.array([[1, 2, 3]])
        np.testing.assert_array_equal(result, expected)
    
    def test_parse_3x3_matrix(self):
        """Test parsing a 3x3 matrix"""
        input_str = "1 2 3; 4 5 6; 7 8 9"
        result = parse_matrix_input(input_str)
        expected = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        np.testing.assert_array_equal(result, expected)
    
    def test_parse_decimal_values(self):
        """Test parsing matrix with decimal values"""
        input_str = "1.5 2.7; 3.9 4.1"
        result = parse_matrix_input(input_str)
        expected = np.array([[1.5, 2.7], [3.9, 4.1]])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_parse_negative_values(self):
        """Test parsing matrix with negative values"""
        input_str = "-1 -2; -3 -4"
        result = parse_matrix_input(input_str)
        expected = np.array([[-1, -2], [-3, -4]])
        np.testing.assert_array_equal(result, expected)
    
    def test_parse_mixed_values(self):
        """Test parsing matrix with mixed positive and negative values"""
        input_str = "-1 2; -3.5 4.2"
        result = parse_matrix_input(input_str)
        expected = np.array([[-1, 2], [-3.5, 4.2]])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_parse_single_value(self):
        """Test parsing a single value"""
        input_str = "5"
        result = parse_matrix_input(input_str)
        expected = np.array([[5]])
        np.testing.assert_array_equal(result, expected)
    
    def test_parse_with_extra_spaces(self):
        """Test parsing with extra spaces"""
        input_str = "1  2  ;  3  4"
        result = parse_matrix_input(input_str)
        expected = np.array([[1, 2], [3, 4]])
        np.testing.assert_array_equal(result, expected)
    
    def test_parse_invalid_format(self):
        """Test parsing invalid format"""
        input_str = "1 2 3 4 5"  # Only one row separator, inconsistent columns
        try:
            result = parse_matrix_input(input_str)
            # If it doesn't raise, it should create a valid matrix
            assert result.ndim == 2
        except ValueError:
            # Also acceptable to raise ValueError
            pass
    
    def test_parse_empty_string(self):
        """Test parsing empty string"""
        with pytest.raises((ValueError, IndexError)):
            parse_matrix_input("")
    
    def test_parse_only_semicolon(self):
        """Test parsing string with only semicolon"""
        with pytest.raises((ValueError, IndexError)):
            parse_matrix_input(";")
    
    def test_parse_non_numeric(self):
        """Test parsing non-numeric values"""
        with pytest.raises(ValueError):
            parse_matrix_input("a b; c d")
    
    def test_parse_scientific_notation(self):
        """Test parsing scientific notation"""
        input_str = "1e2 2e-1; 3e1 4.5e0"
        result = parse_matrix_input(input_str)
        expected = np.array([[100, 0.2], [30, 4.5]])
        np.testing.assert_array_almost_equal(result, expected)


class TestMatrixFormatting:
    """Test matrix formatting functionality"""
    
    def test_format_2x2_matrix(self):
        """Test formatting a 2x2 matrix"""
        matrix = np.array([[1, 2], [3, 4]])
        result = format_matrix(matrix)
        assert "1" in result and "2" in result
        assert "3" in result and "4" in result
        assert isinstance(result, str)
    
    def test_format_1x3_matrix(self):
        """Test formatting a 1x3 matrix"""
        matrix = np.array([[1, 2, 3]])
        result = format_matrix(matrix)
        assert "1" in result and "2" in result and "3" in result
    
    def test_format_decimal_values(self):
        """Test formatting matrix with decimal values"""
        matrix = np.array([[1.5, 2.7], [3.9, 4.1]])
        result = format_matrix(matrix)
        assert "1.5" in result or "1.5" in str(result)
    
    def test_format_large_matrix(self):
        """Test formatting a larger matrix"""
        matrix = np.arange(25).reshape(5, 5)
        result = format_matrix(matrix)
        assert isinstance(result, str)
        assert len(result) > 0
    
    def test_format_single_value(self):
        """Test formatting a single value matrix"""
        matrix = np.array([[5]])
        result = format_matrix(matrix)
        assert "5" in result
    
    def test_format_negative_values(self):
        """Test formatting matrix with negative values"""
        matrix = np.array([[-1, -2], [-3, -4]])
        result = format_matrix(matrix)
        assert "-" in result


class TestRoundTripConversion:
    """Test round-trip parsing and formatting"""
    
    def test_roundtrip_simple_matrix(self):
        """Test that parsed matrix can be formatted and re-parsed"""
        original_str = "1 2; 3 4"
        parsed = parse_matrix_input(original_str)
        formatted = format_matrix(parsed)
        reparsed = parse_matrix_input(formatted)
        np.testing.assert_array_equal(parsed, reparsed)
    
    def test_roundtrip_decimal_matrix(self):
        """Test round-trip with decimal values"""
        matrix = np.array([[1.1, 2.2], [3.3, 4.4]])
        formatted = format_matrix(matrix)
        reparsed = parse_matrix_input(formatted)
        np.testing.assert_array_almost_equal(matrix, reparsed)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
