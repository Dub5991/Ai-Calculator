# AI Calculator Workflows

## Introduction

This directory contains end-to-end workflow guides for the AI Calculator project. Each guide walks through a specific domain of operations, from initial data preparation through result interpretation. The guides are written for practitioners who want to move beyond individual function calls and understand how the operations compose into meaningful computations.

The AI Calculator exposes a layered API: basic linear algebra in `src.operations.linear`, activation functions in `src.operations.activations`, loss functions in `src.operations.losses`, and advanced decompositions and statistical utilities in `src.operations.advanced`. Preprocessing helpers live in `src.operations.utils`. The workflow guides show how to combine these layers coherently.

All code examples assume the package is installed or the project root is on `PYTHONPATH`. Run `pip install -e .` from the project root before following any guide.

---

## Quick Reference Table

| Workflow | File | Description | Estimated Time |
|---|---|---|---|
| Matrix Operations | matrix_operations.md | Inputting matrices, choosing an operation, interpreting shapes, chaining multiply and transpose | 15 min |
| Activation Functions | activation_functions.md | Comparing ReLU, sigmoid, softmax, and GELU on the same input; vanishing gradient context | 15 min |
| Loss Functions | loss_functions.md | Matching loss to task type, MSE vs Huber on outlier data, cross-entropy for probabilities | 20 min |
| Matrix Decompositions | decompositions.md | SVD, QR, eigenvalue decomposition, Cholesky; when to use each | 25 min |
| Model Training Pipeline | model_training_pipeline.md | Normalize data, forward pass, compute loss, gradient descent concept, evaluation | 30 min |

---

## How to Use This Documentation

Each workflow file is self-contained and follows a consistent structure:

1. **Prerequisites** - What you need to know and have installed before starting.
2. **Background** - Conceptual motivation for the operations covered.
3. **Step-by-step instructions** - Numbered steps with runnable code snippets.
4. **What to expect** - Expected output shapes, value ranges, and interpretation guidance.
5. **Troubleshooting** - Common errors and their fixes.
6. **Next steps** - Related workflows and natural extensions.

You do not need to read the workflows in order. If you are working with neural network layers, start with `activation_functions.md`. If you are building a regression pipeline, start with `model_training_pipeline.md` and refer back to `loss_functions.md` for loss selection guidance.

Code snippets use the project's public API only. Internal helpers prefixed with an underscore (e.g., `_check_square`) are not part of the public surface and should not be called directly.

---

## Contributing New Workflows

If you add a new operation or discover a useful pattern not covered by the existing guides, follow these steps to contribute a workflow:

1. Create a new Markdown file in `docs/workflows/` using the naming convention `<topic>.md` (all lowercase, underscores for spaces).
2. Follow the six-section structure described above. All sections are required.
3. Use only the public API (`src.operations.*`). Do not import from internal modules or call private functions.
4. Every code snippet must be self-contained and runnable. Include all necessary `import` statements and any sample data needed.
5. Include at least one worked example that runs from raw input to a final interpreted result.
6. Add a row to the Quick Reference Table in this file with the workflow name, filename, a one-sentence description, and a realistic time estimate.
7. Open a pull request. The PR description should explain what gap in the documentation the new workflow fills.

Workflows should describe real usage patterns, not restate the docstrings. If the docstring already explains what a function does, the workflow should explain why you would call it, when you would prefer it over alternatives, and what you do with the result.
