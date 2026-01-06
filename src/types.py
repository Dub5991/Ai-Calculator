"""
Type definitions for AI Calculation Engine.
"""

from typing import Callable
import numpy as np

# Type aliases
Matrix = np.ndarray
Tensor = np.ndarray
ActivationFn = Callable[[np.ndarray], np.ndarray]
LossFn = Callable[[np.ndarray, np.ndarray], float]
