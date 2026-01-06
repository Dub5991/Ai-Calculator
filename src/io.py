"""
Data import/export utilities.
"""

import json
import numpy as np
from pathlib import Path
from .types import Matrix


def load_csv(filepath: str) -> Matrix:
    """Load matrix from CSV file."""
    data = np.genfromtxt(filepath, delimiter=",", dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def load_json(filepath: str) -> Matrix:
    """Load matrix from JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return np.array(data)


def load_txt(filepath: str) -> Matrix:
    """Load matrix from TXT file (space or comma separated)."""
    data = np.genfromtxt(filepath, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


def load_matrix(filepath: str) -> Matrix:
    """Load matrix from file (auto-detect format)."""
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    suffix = filepath.suffix.lower()
    
    if suffix == ".json":
        return load_json(str(filepath))
    elif suffix == ".csv":
        return load_csv(str(filepath))
    elif suffix == ".txt":
        return load_txt(str(filepath))
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def save_matrix(matrix: Matrix, filepath: str, format: str = "json") -> None:
    """Save matrix to file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "json":
        with open(filepath, "w") as f:
            json.dump(matrix.tolist(), f, indent=2)
    elif format == "csv":
        np.savetxt(filepath, matrix, delimiter=",")
    elif format == "npy":
        np.save(filepath, matrix)
    else:
        raise ValueError(f"Unsupported save format: {format}")
