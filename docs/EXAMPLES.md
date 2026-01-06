# 📚 Code Examples

Complete examples for using the AI Calculation Engine as a library or through the CLI/GUI.

---

## Table of Contents
1. [Linear Algebra](#linear-algebra)
2. [Activation Functions](#activation-functions)
3. [Loss Functions](#loss-functions)
4. [Utility Functions](#utility-functions)
5. [Advanced Usage](#advanced-usage)

---

## Linear Algebra

### Matrix Addition

```python
from src.operations import add_matrices
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

result = add_matrices(A, B)
print(result)
# Output: [[ 6  8]
#          [10 12]]
```

### Matrix Multiplication

```python
from src.operations import multiply_matrices
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

result = multiply_matrices(A, B)
print(result)
# Output: [[19 22]
#          [43 50]]
```

### Matrix Transpose

```python
from src.operations import transpose
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])

result = transpose(A)
print(result)
# Output: [[1 4]
#          [2 5]
#          [3 6]]
```

### Batch Matrix Multiplication

```python
from src.operations import matmul_batch
import numpy as np

# 3D tensor (batch of 2x2 matrices)
A = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
B = np.array([[[1, 0], [0, 1]], [[2, 1], [1, 2]]])

result = matmul_batch(A, B)
print(result.shape)  # (2, 2, 2)
```

---

## Activation Functions

### ReLU (Rectified Linear Unit)

```python
from src.operations import relu
import numpy as np

X = np.array([[-2, -1, 0, 1, 2]])

result = relu(X)
print(result)
# Output: [[0 0 0 1 2]]
```

### Sigmoid

```python
from src.operations import sigmoid
import numpy as np

X = np.array([[-2, -1, 0, 1, 2]])

result = sigmoid(X)
print(result)
# Output: [[0.119 0.269 0.5 0.731 0.881]]
```

### Tanh

```python
from src.operations import tanh_activation
import numpy as np

X = np.array([[-2, -1, 0, 1, 2]])

result = tanh_activation(X)
print(result)
# Output: [[-0.964 -0.762 0.0 0.762 0.964]]
```

### Softmax

```python
from src.operations import softmax
import numpy as np

X = np.array([[1, 2, 3], [3, 2, 1]])

result = softmax(X)
print(result)
# Output: [[0.090 0.245 0.665]
#          [0.665 0.245 0.090]]
```

### Leaky ReLU

```python
from src.operations import leaky_relu
import numpy as np

X = np.array([[-2, -1, 0, 1, 2]])

result = leaky_relu(X)
print(result)
# Output: [[-0.02 -0.01 0. 1. 2.]]
```

---

## Loss Functions

### Mean Squared Error (MSE)

```python
from src.operations import mse_loss
import numpy as np

y_true = np.array([[1, 0], [0, 1]])
y_pred = np.array([[0.9, 0.1], [0.2, 0.8]])

loss = mse_loss(y_true, y_pred)
print(f"MSE: {loss:.6f}")
# Output: MSE: 0.005000
```

### Mean Absolute Error (MAE)

```python
from src.operations import mae_loss
import numpy as np

y_true = np.array([[1, 0], [0, 1]])
y_pred = np.array([[0.9, 0.1], [0.2, 0.8]])

loss = mae_loss(y_true, y_pred)
print(f"MAE: {loss:.6f}")
# Output: MAE: 0.125000
```

### Cross-Entropy Loss

```python
from src.operations import cross_entropy_loss
import numpy as np

y_true = np.array([[1, 0], [0, 1]])
y_pred = np.array([[0.9, 0.1], [0.2, 0.8]])

loss = cross_entropy_loss(y_true, y_pred)
print(f"Cross-Entropy: {loss:.6f}")
# Output: Cross-Entropy: 0.223144
```

---

## Utility Functions

### Normalize (Min-Max Scaling)

```python
from src.operations import normalize
import numpy as np

X = np.array([[1, 2, 3], [4, 5, 6]])

result = normalize(X)
print(result)
# Output: [[0.  0.2 0.4]
#          [0.6 0.8 1. ]]
```

### Standardize (Z-Score Normalization)

```python
from src.operations import standardize
import numpy as np

X = np.array([[1, 2, 3], [4, 5, 6]])

result = standardize(X)
print(result)
# Output: [[-1.463... -0.877... -0.291...]
#          [ 0.291...  0.877...  1.463...]]
```

### Clip Values

```python
from src.operations import clip
import numpy as np

X = np.array([[1, 2, 3], [4, 5, 6]])

result = clip(X, min_val=2, max_val=5)
print(result)
# Output: [[2 2 3]
#          [4 5 5]]
```

### Argmax

```python
from src.operations import argmax
import numpy as np

X = np.array([[1, 3, 2], [4, 2, 5]])

result = argmax(X)
print(result)
# Output: [1 2]  (indices of max values per row)
```

---

## Advanced Usage

### Chaining Operations

```python
from src.operations import normalize, relu, transpose
import numpy as np

# Chain multiple operations
X = np.array([[-2, -1, 0], [1, 2, 3]])

# Normalize → ReLU → Transpose
X = normalize(X)      # Scale to [0, 1]
X = relu(X)           # Apply ReLU
X = transpose(X)      # Transpose result

print(X)
```

### Batch Processing

```python
from src.io import load_matrix, save_matrix
from src.operations import normalize, standardize
import numpy as np

# Load data
data = load_matrix('data.csv')

# Process multiple datasets
for i in range(5):
    # Apply operations
    normalized = normalize(data)
    standardized = standardize(data)
    
    # Save results
    save_matrix(normalized, f'output_norm_{i}.csv')
    save_matrix(standardized, f'output_std_{i}.csv')
```

### Working with 3D Tensors

```python
from src.operations import matmul_batch, normalize
import numpy as np

# Create 3D tensor (batch_size=32, height=28, width=28)
batch = np.random.randn(32, 28, 28)

# Normalize each image in batch
for i in range(batch.shape[0]):
    batch[i] = normalize(batch[i])

print(f"Batch shape: {batch.shape}")
```

### Custom Pipeline

```python
from src.operations import sigmoid, transpose, normalize
from src.io import load_matrix, save_matrix
import numpy as np

class NeuralPipeline:
    def __init__(self, input_file):
        self.data = load_matrix(input_file)
    
    def preprocess(self):
        """Normalize input data"""
        self.data = normalize(self.data)
        return self
    
    def forward(self, activation=sigmoid):
        """Apply activation function"""
        self.data = activation(self.data)
        return self
    
    def save(self, output_file):
        """Save results"""
        save_matrix(self.data, output_file)
        return self

# Usage
pipeline = (NeuralPipeline('input.csv')
    .preprocess()
    .forward(activation=sigmoid)
    .save('output.csv'))
```

---

## CLI Usage Examples

### Interactive Mode

```bash
$ python ai_engine.py

# Select Option 2 (AI Calculator)
# Menu appears...

# Input matrices, select operations, view results
```

### Matrix Import

```bash
$ python ai_engine.py
# Select Option 2 (CLI)
# Select "Import Matrix" option
# Choose CSV, JSON, or TXT file
```

### Batch Operations

Enter Matrix A:
```
3 3
1 2 3
4 5 6
7 8 9
```

Enter Matrix B:
```
3 3
1 0 0
0 1 0
0 0 1
```

Select Operation → View Results

---

## GUI Usage Examples

### Matrix Building

1. Launch: `python ai_engine.py` → Select Option 3
2. Set Matrix A dimensions (e.g., 3×3)
3. Enter values in grid
4. Set Matrix B dimensions
5. Click operation button
6. View results in Results panel

### Data Import

1. Click "📁 Import" button
2. Select CSV/JSON/TXT file
3. Matrix dimensions auto-populate
4. Values fill grid automatically
5. Ready to compute

---

## Performance Tips

### For Large Matrices
```python
# Use NumPy operations directly for very large arrays
# Library operations optimized for moderate sizes

import numpy as np
from src.operations import normalize

# This works efficiently
large_matrix = np.random.randn(10000, 10000)
normalized = normalize(large_matrix)
```

### For Repeated Operations
```python
# Cache normalized data if using multiple times
from src.operations import normalize

data = normalize(original_data)  # Compute once
result1 = some_operation(data)
result2 = another_operation(data)
result3 = third_operation(data)
```

---

## Common Patterns

### Train/Test Split Preprocessing
```python
from src.operations import standardize, clip
import numpy as np

X = np.random.randn(1000, 50)

# Standardize
X = standardize(X)

# Clip outliers
X = clip(X, min_val=-3, max_val=3)

# Split
train_idx = int(0.8 * len(X))
X_train, X_test = X[:train_idx], X[train_idx:]
```

### Batch Prediction with Loss
```python
from src.operations import sigmoid, mse_loss
import numpy as np

# Simulate model predictions
y_pred = sigmoid(np.random.randn(100, 10))
y_true = np.random.randint(0, 2, (100, 10))

# Calculate loss
loss = mse_loss(y_true, y_pred)
print(f"Loss: {loss:.4f}")
```

---

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for API reference and architecture details.
