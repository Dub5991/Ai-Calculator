# 🏗️ Architecture

Deep dive into the design, patterns, and structure of the AI Calculation Engine.

---

## Table of Contents
1. [System Design](#system-design)
2. [Module Structure](#module-structure)
3. [Design Patterns](#design-patterns)
4. [Data Flow](#data-flow)
5. [Extension Points](#extension-points)

---

## System Design

### High-Level Overview

```
┌─────────────────────────────────────────┐
│         Entry Point: ai_engine.py       │
│  (Main menu, routing, orchestration)    │
└──────────────┬──────────────────────────┘
               │
       ┌───────┼───────┐
       │       │       │
       ▼       ▼       ▼
    [CLI]   [GUI]   [Quiz]
       │       │       │
       └───────┴───────┴─────┐
                             │
                 ┌───────────▼─────────────┐
                 │   Operations (18 funcs) │
                 │  ├─ Linear Algebra (6)  │
                 │  ├─ Activations (5)     │
                 │  ├─ Losses (3)          │
                 │  └─ Utils (4)           │
                 └────────┬────────────────┘
                          │
                 ┌────────▼─────────┐
                 │   Core Modules   │
                 ├─ io.py (I/O)     │
                 ├─ parser.py       │
                 └─ config.py       │
```

### Component Responsibilities

| Component | Responsibility |
|-----------|-----------------|
| **ai_engine.py** | Application entry point, menu routing |
| **cli.py** | Command-line interface with ANSI styling |
| **gui.py** | Tkinter GUI with modern dark theme |
| **operations/** | 18 core mathematical operations |
| **io.py** | File I/O (CSV, JSON, TXT) |
| **parser.py** | Input validation and parsing |
| **config.py** | Application constants |
| **types.py** | Type definitions and constants |

---

## Module Structure

### 1. Linear Algebra Module (`operations/linear.py`)

**Functions:**
- `add_matrices(A, B)` - Element-wise addition
- `subtract_matrices(A, B)` - Element-wise subtraction
- `multiply_matrices(A, B)` - Matrix multiplication
- `divide_matrices(A, B)` - Element-wise division
- `transpose(A)` - Matrix transpose
- `matmul_batch(A, B)` - Batch matrix multiplication

**Key Constraints:**
- Requires 2D arrays (or 3D for batch operations)
- Matrix dimensions must be compatible for multiplication
- Division by zero returns inf/nan (follows NumPy behavior)

### 2. Activations Module (`operations/activations.py`)

**Functions:**
- `relu(X)` - ReLU activation (max(0, x))
- `leaky_relu(X)` - Leaky ReLU with α=0.01
- `sigmoid(X)` - Logistic function
- `tanh_activation(X)` - Hyperbolic tangent
- `softmax(X)` - Softmax normalization

**Characteristics:**
- All operations are element-wise
- Softmax is row-wise normalization
- Output range depends on activation type

### 3. Losses Module (`operations/losses.py`)

**Functions:**
- `mse_loss(y_true, y_pred)` - Mean Squared Error
- `mae_loss(y_true, y_pred)` - Mean Absolute Error
- `cross_entropy_loss(y_true, y_pred)` - Cross-Entropy

**Input Requirements:**
- y_true: Ground truth labels (0s and 1s for classification)
- y_pred: Predicted probabilities (0-1 range)
- Same shape expected

### 4. Utils Module (`operations/utils.py`)

**Functions:**
- `normalize(X, axis=None)` - Min-max scaling to [0, 1]
- `standardize(X, axis=None)` - Z-score normalization
- `clip(X, min_val, max_val)` - Clamp values to range
- `argmax(X, axis=1)` - Find maximum value indices

**Use Cases:**
- Normalize: Feature scaling before ML models
- Standardize: Gaussian normalization
- Clip: Remove outliers
- Argmax: Get predicted class indices

---

## Design Patterns

### 1. Modular Architecture

**Principle:** Each operation category in separate module

```python
# Easy to find and maintain operations
from src.operations.linear import transpose
from src.operations.activations import relu
from src.operations.losses import mse_loss
```

**Benefits:**
- Clear separation of concerns
- Easy to test individual modules
- Simple to add new operations

### 2. Type Hints

**Applied throughout:** Complete type annotations for IDE support

```python
def multiply_matrices(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Multiply two matrices A @ B."""
```

**Benefits:**
- IDE auto-completion
- Type checking with mypy/pylance
- Better documentation
- Fewer runtime errors

### 3. Factory Pattern (in CLI)

**Usage:** Menu-driven operation selection and dispatch

```python
operations = {
    "relu": operations.relu,
    "sigmoid": operations.sigmoid,
    # ... more operations
}
selected_op = operations[user_choice]
result = selected_op(matrix_a)
```

**Benefits:**
- Decouples operation logic from selection
- Easy to add/remove operations
- Clean menu implementation

### 4. Observer Pattern (in GUI)

**Status updates:** GUI updates status bar on operation completion

```python
def update_status(message, status_type="info"):
    """Update status bar - observed by GUI."""
    status_label.config(text=f"● {message}")
```

**Benefits:**
- Real-time user feedback
- Non-blocking status updates
- Clear operation flow

---

## Data Flow

### CLI Operation Flow

```
User Input
    ↓
[Parser] - Validate input format
    ↓
[Operation] - Execute mathematical operation
    ↓
[Formatter] - Format results for display
    ↓
[Output] - Display to terminal with colors
```

### GUI Operation Flow

```
User Interaction (Button Click)
    ↓
[Grid Extractor] - Get matrix values from grid cells
    ↓
[Validator] - Validate numeric input
    ↓
[Operation] - Execute mathematical operation
    ↓
[Result Formatter] - Format with shape info
    ↓
[GUI Update] - Display in result text widget
    ↓
[Status Update] - Show success/error message
```

### Data Import Flow

```
File Selection
    ↓
[File Reader] - Read CSV/JSON/TXT
    ↓
[Parser] - Parse to NumPy array
    ↓
[Validator] - Verify array shape
    ↓
[Grid Update] - Populate GUI/CLI with values
```

---

## Extension Points

### Adding a New Operation

**Step 1:** Add function to appropriate module

```python
# In src/operations/losses.py
def custom_loss(y_true, y_pred):
    """Custom loss function."""
    return np.mean((y_true - y_pred) ** 3)
```

**Step 2:** Export in `__init__.py`

```python
# In src/operations/__init__.py
from .losses import custom_loss

__all__ = [
    # ... existing
    "custom_loss"
]
```

**Step 3:** Add to CLI menu

```python
# In src/cli.py
"Custom Loss": lambda: execute_operation(
    operations.custom_loss, "Custom Loss(A, B)", "a", "b"
),
```

**Step 4:** Add to GUI buttons

```python
# In src/gui.py
("Custom", lambda: execute_operation(
    operations.custom_loss, "Custom Loss", "a", "b"
)),
```

### Creating Custom Interface

**Template:**

```python
def launch_custom_interface():
    """Custom interface implementation."""
    from src.operations import *
    from src.io import load_matrix, save_matrix
    
    # Your implementation here
    pass

# Wire into ai_engine.py menu
if choice == "6":
    launch_custom_interface()
```

### Adding New File Format Support

**In `src/io.py`:**

```python
def load_matrix(file_path):
    """Enhanced with new format support."""
    if file_path.endswith('.xyz'):
        return _load_xyz(file_path)
    # ... existing formats

def _load_xyz(file_path):
    """Load custom XYZ format."""
    # Implementation
    return np.array(...)
```

---

## Code Organization

### Dependency Graph

```
ai_engine.py
├─ cli.py
│  ├─ operations/
│  ├─ io.py
│  └─ parser.py
├─ gui.py
│  ├─ operations/
│  └─ io.py
└─ quiz.py

operations/
├─ linear.py
├─ activations.py
├─ losses.py
└─ utils.py

[No circular dependencies]
```

### Import Strategy

- **Minimal imports:** Each module imports only what it needs
- **Lazy imports:** GUI imports only when needed
- **Clear paths:** Relative imports within package

```python
# Good - minimal specific import
from src.operations import relu

# Avoid - full module import
import src.operations  # Less clear, full namespace
```

---

## Performance Considerations

### Operation Complexity

| Operation | Time Complexity | Space Complexity |
|-----------|-----------------|------------------|
| Add/Subtract | O(n) | O(n) |
| Multiply (n×n) | O(n³) naive, O(n²·⁸⁰⁷) with Strassen | O(n²) |
| Transpose | O(n) | O(n) |
| Sigmoid/ReLU | O(n) | O(n) |
| Normalize | O(n) | O(n) |

### Optimization Opportunities

1. **GPU Acceleration** - Use CuPy for CUDA support
2. **Sparse Matrices** - Use scipy.sparse for large sparse matrices
3. **Parallel Processing** - Use Numba JIT compilation
4. **Memory Pooling** - Reuse buffers for repeated operations

---

## Error Handling

### Validation Strategy

```python
# Input validation in each operation
if A.ndim != 2 or B.ndim != 2:
    raise ValueError("Matrices must be 2D")

if A.shape[1] != B.shape[0]:
    raise ValueError("Incompatible dimensions for multiplication")

# Graceful degradation
try:
    result = operation(A, B)
except Exception as e:
    return {"error": str(e), "status": "failed"}
```

### Error Messages

- **Clear:** Describe what went wrong
- **Actionable:** Suggest how to fix it
- **Specific:** Include dimension info

Example:
```
❌ Error: Matrix multiplication requires A.columns == B.rows
   Got: A(3×4) × B(3×4)
   Fix: Transpose B or use different matrices
```

---

## Testing Strategy

### Test Coverage

- **Unit Tests:** Each operation tested independently
- **Edge Cases:** Null values, single elements, large matrices
- **Integration Tests:** File I/O with operations
- **UI Tests:** CLI/GUI user flows

### Running Tests

```bash
# All tests
python -m pytest src/tests/

# Specific module
python -m pytest src/tests/test_operations.py

# With coverage
python -m pytest --cov=src src/tests/
```

---

## Future Architecture Enhancements

1. **Plugin System** - Load custom operations at runtime
2. **REST API** - FastAPI wrapper for web deployment
3. **Caching** - Memoize operation results
4. **Async Support** - Concurrent operation execution
5. **Distributed Computing** - Support for distributed matrices

---

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for development setup and contribution guidelines.
