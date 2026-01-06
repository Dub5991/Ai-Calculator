"""Tests for I/O module"""
import json
import tempfile
from pathlib import Path
import numpy as np
import pytest
from src.io import (
    load_matrix, save_matrix, load_csv, load_json, load_txt
)


class TestIOOperations:
    """Test I/O operations"""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test files"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)
    
    def test_save_and_load_json(self, temp_dir):
        """Test saving and loading JSON matrix"""
        matrix = [[1, 2, 3], [4, 5, 6]]
        filepath = temp_dir / "test.json"
        
        save_matrix(matrix, str(filepath))
        loaded = load_matrix(str(filepath))
        
        np.testing.assert_array_equal(loaded, np.array(matrix))
    
    def test_save_and_load_csv(self, temp_dir):
        """Test saving and loading CSV matrix"""
        matrix = [[1, 2, 3], [4, 5, 6]]
        filepath = temp_dir / "test.csv"
        
        save_matrix(matrix, str(filepath))
        loaded = load_matrix(str(filepath))
        
        np.testing.assert_array_almost_equal(loaded, np.array(matrix, dtype=float))
    
    def test_load_json_direct(self, temp_dir):
        """Test loading JSON directly"""
        matrix = [[1.5, 2.5], [3.5, 4.5]]
        filepath = temp_dir / "matrix.json"
        
        with open(filepath, 'w') as f:
            json.dump(matrix, f)
        
        loaded = load_json(str(filepath))
        np.testing.assert_array_equal(loaded, np.array(matrix))
    
    def test_load_csv_direct(self, temp_dir):
        """Test loading CSV directly"""
        filepath = temp_dir / "matrix.csv"
        
        with open(filepath, 'w') as f:
            f.write("1,2,3\n4,5,6\n")
        
        loaded = load_csv(str(filepath))
        expected = np.array([[1., 2., 3.], [4., 5., 6.]])
        np.testing.assert_array_almost_equal(loaded, expected)
    
    def test_load_txt_direct(self, temp_dir):
        """Test loading TXT directly"""
        filepath = temp_dir / "matrix.txt"
        
        with open(filepath, 'w') as f:
            f.write("1 2 3\n4 5 6\n")
        
        loaded = load_txt(str(filepath))
        expected = np.array([[1., 2., 3.], [4., 5., 6.]])
        np.testing.assert_array_almost_equal(loaded, expected)
    
    def test_auto_detect_json(self, temp_dir):
        """Test auto-detection of JSON format"""
        matrix = {"type": "matrix", "data": [[1, 2], [3, 4]]}
        filepath = temp_dir / "matrix.json"
        
        with open(filepath, 'w') as f:
            json.dump(matrix, f)
        
        loaded = load_matrix(str(filepath))
        assert loaded is not None
    
    def test_auto_detect_csv(self, temp_dir):
        """Test auto-detection of CSV format"""
        filepath = temp_dir / "matrix.csv"
        
        with open(filepath, 'w') as f:
            f.write("1,2,3\n4,5,6\n")
        
        loaded = load_matrix(str(filepath))
        expected = np.array([[1., 2., 3.], [4., 5., 6.]])
        np.testing.assert_array_almost_equal(loaded, expected)
    
    def test_auto_detect_txt(self, temp_dir):
        """Test auto-detection of TXT format"""
        filepath = temp_dir / "matrix.txt"
        
        with open(filepath, 'w') as f:
            f.write("1 2 3\n4 5 6\n")
        
        loaded = load_matrix(str(filepath))
        expected = np.array([[1., 2., 3.], [4., 5., 6.]])
        np.testing.assert_array_almost_equal(loaded, expected)
    
    def test_load_nonexistent_file(self):
        """Test loading nonexistent file"""
        with pytest.raises(FileNotFoundError):
            load_matrix("/nonexistent/path/matrix.json")
    
    def test_save_numpy_array(self, temp_dir):
        """Test saving numpy array"""
        matrix = np.array([[1, 2], [3, 4]])
        filepath = temp_dir / "numpy_matrix.json"
        
        save_matrix(matrix, str(filepath))
        loaded = load_matrix(str(filepath))
        
        np.testing.assert_array_equal(loaded, matrix)
    
    def test_csv_with_decimals(self, temp_dir):
        """Test CSV with decimal values"""
        filepath = temp_dir / "decimals.csv"
        
        with open(filepath, 'w') as f:
            f.write("1.5,2.7,3.9\n4.1,5.3,6.2\n")
        
        loaded = load_csv(str(filepath))
        expected = np.array([[1.5, 2.7, 3.9], [4.1, 5.3, 6.2]])
        np.testing.assert_array_almost_equal(loaded, expected)
    
    def test_empty_matrix_handling(self, temp_dir):
        """Test handling of empty matrices"""
        filepath = temp_dir / "empty.csv"
        
        with open(filepath, 'w') as f:
            f.write("")
        
        # Should handle gracefully
        try:
            loaded = load_csv(str(filepath))
            assert loaded.size == 0 or loaded.shape[0] == 0
        except ValueError:
            # Also acceptable to raise ValueError for empty file
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
