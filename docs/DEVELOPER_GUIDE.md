# Developer Guide

**AI Calculation Engine v1.0**  
**Status**: ✅ Production Ready  
**Last Updated**: January 6, 2026

---

## Quick Reference

| Category | Details |
|----------|---------|
| **Entry Point** | `ai_engine.py` |
| **Python Version** | 3.8+ |
| **Core Dependencies** | NumPy 1.21.0+ |
| **Total Modules** | 18 Python files |
| **Operations** | 18 functions (6 linear, 5 activations, 3 losses, 4 utilities) |
| **Test Coverage** | 90+ tests |
| **Code Quality** | Zero redundancy, fully coherent |

---

## Architecture Overview

### Project Structure
```
ai_calculation_engine/
├── ai_engine.py              # ⭐ Main entry point
├── src/
│   ├── cli.py               # CLI interface (290 lines)
│   ├── gui.py               # GUI interface (401 lines)
│   ├── operations/          # Core operations (18 functions)
│   │   ├── linear.py        # Matrix operations
│   │   ├── activations.py   # Neural network activations
│   │   ├── losses.py        # Loss calculations
│   │   └── utils.py         # Utilities
│   ├── io.py                # File import/export
│   ├── parser.py            # Matrix parsing
│   ├── config.py            # Configuration
│   └── types.py             # Type definitions
└── tests/                   # Test suite (90+ tests)
```

### Key Design Principles
- **Modular**: Clear separation of concerns
- **Type-Safe**: Full type hints throughout
- **Tested**: 90+ comprehensive unit tests
- **DRY**: Single source of truth for all config
- **Clean**: Zero dead code, no redundancy

---

## Core Operations

### Linear Algebra (6 operations)
```python
from src.operations import add_matrices, subtract_matrices, multiply_matrices
from src.operations import divide_matrices, transpose, matmul_batch
```

### Activation Functions (5 functions)
```python
from src.operations import relu, leaky_relu, sigmoid, tanh_activation, softmax
```

### Loss Functions (3 functions)
```python
from src.operations import mse_loss, mae_loss, cross_entropy_loss
```

### Utilities (4 functions)
```python
from src.operations import normalize, standardize, clip, argmax
```

---

## Development Workflow

### Setup
```bash
# Clone and install
git clone <repo-url>
cd ai_calculation_engine
pip install -r requirements.txt

# Run application
python ai_engine.py

# Run tests
pytest src/tests/ -v
```

### Adding New Operations
1. Add function to appropriate module in `src/operations/`
2. Export in `src/operations/__init__.py`
3. Add tests in `src/tests/test_operations.py`
4. Update CLI menu in `src/cli.py` (if needed)
5. Update GUI buttons in `src/gui.py` (if needed)

### Adding New File Formats
1. Add loader function to `src/io.py`
2. Update `load_matrix()` auto-detection
3. Add tests in `src/tests/test_io.py`
4. Update `src/config.py` SUPPORTED_FORMATS

---

## Code Quality Standards

### Type Hints
✅ All functions use type hints  
✅ Type aliases defined in `src/types.py`  
✅ Return types specified

### Error Handling
✅ Input validation on all operations  
✅ Informative error messages  
✅ Graceful failure handling

### Testing
✅ 90+ unit tests  
✅ Edge case coverage  
✅ Round-trip data conversion tests

---

## Technical Details

### Import Structure
- Operations modules use `..types` (parent package)
- Main src modules use `.types` (same package)
- No circular dependencies

### Configuration
- Version: `src/__init__.py` (single source of truth)
- App settings: `src/config.py`
- Numerical constants: EPSILON, SIGMOID_CLIP_MIN/MAX

### GUI Theme
- Background: `#0b1220` (dark blue)
- Accent: `#22d3ee` (cyan)
- Card: `#111827` (dark gray)
- Font: Segoe UI / Cascadia Mono

---

## Deployment Checklist

- [x] All imports correct and working
- [x] Zero dead code or redundancy
- [x] 90+ tests passing
- [x] Type hints throughout
- [x] Error handling implemented
- [x] Documentation complete
- [x] Entry point clearly marked
- [x] Ready for PyPI publication

---

## Version History

### v1.0.0 (January 6, 2026)
- Initial production release
- 18 core operations
- CLI and GUI interfaces
- Full test coverage
- Complete documentation

---

## Support

- **Entry Point**: `python ai_engine.py`
- **Documentation**: See `README.md`
- **Issues**: Open GitHub issue
- **Tests**: `pytest src/tests/ -v`

---

*For user documentation, see README.md in project root*
