"""
Project configuration and constants.
"""

# Application info
APP_NAME = "AI Calculation Engine"

# Supported file formats
SUPPORTED_FORMATS = {
    "json": "JSON Array",
    "csv": "CSV Matrix",
    "txt": "Text File",
    "npy": "NumPy Binary",
}

# Numerical constants
EPSILON = 1e-8
SIGMOID_CLIP_MIN = -500
SIGMOID_CLIP_MAX = 500
