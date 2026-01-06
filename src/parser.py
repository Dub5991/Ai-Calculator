"""
Matrix parsing utilities for CLI input.
"""

from typing import List
import numpy as np
from .types import Matrix


def parse_matrix_input(raw: str) -> Matrix:
    """Parse user input like '1 2 3; 4 5 6' into a NumPy array."""
    try:
        rows: List[List[float]] = []
        for row in raw.split(";"):
            cleaned = row.strip()
            if not cleaned:
                continue
            numbers = [float(x) for x in cleaned.replace(",", " ").split()]
            rows.append(numbers)
        if not rows:
            raise ValueError("No rows provided")
        first_len = len(rows[0])
        if any(len(r) != first_len for r in rows):
            raise ValueError("Rows must have the same length")
        return np.array(rows)
    except ValueError as exc:
        raise ValueError(f"Could not parse matrix: {exc}")


def format_matrix(matrix: Matrix) -> str:
    """Format matrix for display."""
    return f"Matrix (shape {matrix.shape}):\n{matrix}"
