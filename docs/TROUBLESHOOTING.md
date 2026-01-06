# 🐛 Troubleshooting

Common issues and solutions for the AI Calculation Engine.

---

## Installation Issues

### ModuleNotFoundError: No module named 'tkinter'

**Problem:** GUI won't launch, error: `No module named 'tkinter'`

**Solutions:**

**Windows:**
- Reinstall Python with Tcl/Tk option selected
- Or install via Windows Store

**macOS:**
```bash
# Using Homebrew
brew install python-tk@3.9

# Or reinstall Python from python.org
```

**Ubuntu/Debian:**
```bash
sudo apt-get install python3-tk
# Or for specific version:
sudo apt-get install python3.9-tk
```

**Fedora/RHEL:**
```bash
sudo dnf install python3-tkinter
```

---

### ModuleNotFoundError: No module named 'numpy'

**Problem:** Error when running: `No module named 'numpy'`

**Solution:**
```bash
# Install dependencies
pip install -r requirements.txt

# Or install NumPy directly
pip install numpy>=1.21.0
```

---

### Import Error: "No module named 'src'"

**Problem:** Error when running from wrong directory

**Solution:**
```bash
# Make sure you're in project root directory
cd ai_calculation_engine

# Then run
python ai_engine.py
```

---

## Runtime Issues

### GUI Window Won't Open

**Problem:** GUI fails to launch, no error message

**Solutions:**

1. **Check display/environment:**
   ```bash
   # Try with verbosity
   python -u ai_engine.py
   ```

2. **Check Tkinter installation:**
   ```python
   python -c "import tkinter; print('Tkinter OK')"
   ```

3. **Check for X11 on Linux:**
   ```bash
   echo $DISPLAY  # Should show something like :0
   # If empty, Tkinter won't work in headless environment
   ```

4. **DPI Scaling issue on Windows:**
   - GUI appears small/blurry
   - Try: Control Panel → Display → Scale and layout
   - Set to 100% and restart application

---

### CLI Menu Not Responding

**Problem:** Menu shows but selections don't work

**Solutions:**

1. **Check Python version:**
   ```bash
   python --version  # Should be 3.8+
   ```

2. **Verify input format:**
   - Use numeric input only
   - Don't include commas or special characters

3. **Try fresh input:**
   ```bash
   python ai_engine.py
   # Press Ctrl+C to cancel current operation
   # Then try again
   ```

---

### Operations Return NaN or Inf

**Problem:** Results show NaN, Inf, or unexpected values

**Causes and Solutions:**

1. **Division by Zero:**
   ```python
   # Problem: Dividing by zero matrix
   A = [[1, 2], [3, 4]]
   B = [[0, 0], [0, 0]]
   result = divide_matrices(A, B)  # Returns inf/nan
   
   # Solution: Check for zero values
   if np.any(B == 0):
       print("Warning: Division by zero!")
   ```

2. **Overflow in Softmax:**
   ```python
   # Problem: Large values cause overflow
   X = [[1000, 2000, 3000]]
   result = softmax(X)  # May return nan
   
   # Solution: Normalize first
   X = normalize(X)
   result = softmax(X)
   ```

3. **Cross-Entropy with Invalid Probabilities:**
   ```python
   # Problem: Predictions outside [0, 1]
   y_pred = [[-0.5, 1.5]]  # Invalid!
   result = cross_entropy_loss(y_true, y_pred)  # Returns nan
   
   # Solution: Apply sigmoid first
   y_pred = sigmoid(raw_scores)
   result = cross_entropy_loss(y_true, y_pred)
   ```

---

## Data/File Issues

### Import Matrix Fails - File Not Found

**Problem:** Error when importing matrix file

**Solutions:**

1. **Check file path:**
   ```bash
   # Use absolute path or ensure file is in current directory
   # Windows: C:\Users\YourName\Documents\matrix.csv
   # Linux/Mac: /home/user/matrix.csv
   ```

2. **Check file format:**
   ```bash
   # Supported formats: CSV, JSON, TXT
   # File must be in current directory or specify full path
   ```

3. **Check file permissions:**
   ```bash
   # File must be readable
   ls -l matrix.csv  # Check permissions (Linux/Mac)
   ```

---

### Import Matrix Wrong Dimensions

**Problem:** File imports but dimensions are wrong

**Solutions:**

1. **CSV Format Must Be:**
   ```csv
   3,3
   1,2,3
   4,5,6
   7,8,9
   ```
   First line: rows,cols
   Following lines: matrix data

2. **JSON Format:**
   ```json
   [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
   ```

3. **Text Format:**
   ```
   1 2 3
   4 5 6
   7 8 9
   ```
   Space or tab-separated

---

### Import Matrix Conversion Error

**Problem:** "ValueError: could not convert string to float"

**Causes:**

1. **Non-numeric values in file:**
   - Remove headers, labels, or text
   - Ensure all values are numbers

2. **Wrong delimiter:**
   - CSV uses commas
   - TXT uses spaces or tabs
   - JSON uses brackets

**Solution:**
```bash
# Clean the file first
# Remove any non-numeric content
# Save as pure number grid
```

---

## Performance Issues

### Slow Operations

**Problem:** Operations taking too long

**Solutions:**

1. **Check matrix size:**
   - Matrix multiply on 10000×10000 is slow (normal)
   - Keep matrices under 5000×5000 for quick responses

2. **Reduce matrix size:**
   ```python
   # Large matrix
   A = np.random.randn(10000, 10000)
   
   # Use smaller subset
   A_small = A[:1000, :1000]
   result = multiply_matrices(A_small, B_small)
   ```

3. **Use CLI instead of GUI for large datasets:**
   ```bash
   python ai_engine.py
   # Select Option 2 (CLI)
   # CLI is faster for batch operations
   ```

---

### Memory Issues / Out of Memory

**Problem:** "MemoryError" or system becomes unresponsive

**Causes:**

- Very large matrix operations (>100000 elements)
- Multiple large operations without clearing

**Solutions:**

1. **Reduce matrix size:**
   ```python
   # Max safe size depends on RAM
   # For 8GB RAM: max ~5000×5000 double array
   A = np.random.randn(5000, 5000)  # Safe
   B = np.random.randn(10000, 10000)  # Risky
   ```

2. **Use data types efficiently:**
   ```python
   # Use float32 instead of float64 (half the memory)
   A = np.random.randn(10000, 10000).astype(np.float32)
   ```

3. **Clear unused data:**
   ```python
   del large_matrix  # Free memory
   ```

---

## GUI-Specific Issues

### GUI Buttons Not Responsive

**Problem:** Click buttons but nothing happens

**Solutions:**

1. **Ensure matrices are populated:**
   - Matrix A and B must have valid numbers
   - Empty cells default to 0

2. **Check matrix dimensions match operation:**
   - Addition/Subtraction: Same size
   - Multiplication: A.cols == B.rows
   - Element-wise: Any compatible size

3. **Try re-sizing window:**
   - Sometimes rendering issues
   - Close and reopen GUI

---

### GUI Text Appears Garbled

**Problem:** Text shows as boxes or strange characters

**Solutions:**

1. **Font issue on Linux:**
   ```bash
   # Install required fonts
   sudo apt-get install fonts-dejavu fonts-liberation
   ```

2. **Terminal encoding on Windows:**
   ```bash
   # Force UTF-8
   python -X utf8=1 ai_engine.py
   ```

---

### GUI Colors Look Wrong

**Problem:** Dark theme not showing properly

**Solutions:**

1. **Windows High Contrast Mode:**
   - Settings → Ease of Access → High Contrast
   - Disable high contrast mode

2. **Try different theme:**
   - Edit `src/gui.py` colors section
   - Change hex color values

3. **Graphics driver issue:**
   - Update GPU drivers
   - Try running in compatibility mode

---

## CLI-Specific Issues

### CLI Colors Not Showing

**Problem:** Terminal output is plain white/gray

**Solutions:**

1. **Windows CMD (Command Prompt):**
   - Uses older terminal
   - Upgrade to Windows Terminal:
     ```bash
     winget install Microsoft.WindowsTerminal
     ```

2. **Enable ANSI in Windows Terminal:**
   - Run in Windows Terminal (not cmd.exe)
   - Select Option 2 (CLI) - colors will show

3. **Linux/Mac:**
   - Colors should work automatically
   - Try: `echo $TERM` → Should show something like "xterm-256color"

---

### CLI Input Not Accepted

**Problem:** Pressing Enter doesn't advance menu

**Solutions:**

1. **Input format:**
   - Select numbers only (1, 2, 3, etc.)
   - Press Enter after selection
   - Don't include extra spaces

2. **Stuck input:**
   - Press Ctrl+C to cancel
   - Start over with: `python ai_engine.py`

---

## Test Issues

### Tests Failing

**Problem:** `pytest` shows failures

**Solutions:**

1. **Run from project root:**
   ```bash
   cd ai_calculation_engine
   python -m pytest src/tests/ -v
   ```

2. **Check Python version:**
   ```bash
   python --version  # Should be 3.8+
   ```

3. **Reinstall dependencies:**
   ```bash
   pip install -r requirements.txt --force-reinstall
   python -m pytest src/tests/ -v
   ```

---

### Specific Test Failing

**Problem:** One test fails but others pass

**Solutions:**

1. **Run single test for details:**
   ```bash
   python -m pytest src/tests/test_operations.py::test_relu -v
   ```

2. **Check operation constraints:**
   - Matrix dimensions
   - Value ranges
   - Input types

---

## Getting More Help

### Debug Mode

Enable verbose output:
```bash
# More detailed error messages
python -u ai_engine.py -v

# Show full stack trace
python -X dev ai_engine.py
```

### Check Installation

```bash
# Verify all modules
python -c "
import sys
print(f'Python: {sys.version}')
import numpy as np
print(f'NumPy: {np.__version__}')
import tkinter
print('Tkinter: OK')
from src.operations import relu
print('Operations: OK')
"
```

### Report an Issue

When reporting bugs, include:
1. Python version: `python --version`
2. NumPy version: `python -c "import numpy; print(numpy.__version__)"`
3. Full error message (copy paste from terminal)
4. Steps to reproduce
5. Your operating system

---

## Common Success Indicators

✅ **All good when:**
- `python ai_engine.py` shows colorful menu
- Options 2 and 3 launch without errors
- Matrix import works correctly
- Operations complete in <1 second
- Results display properly

---

## Still Having Issues?

1. Check [EXAMPLES.md](EXAMPLES.md) for usage examples
2. Review [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for detailed setup
3. Check [ARCHITECTURE.md](ARCHITECTURE.md) for technical details
4. Verify all dependencies: `pip list`
5. Try a clean installation: `pip install -r requirements.txt --force-reinstall`
