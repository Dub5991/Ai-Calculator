# AI Calculator Use Cases

This document provides an index of documented use cases for the AI Calculator project. Each use case demonstrates how the project's mathematical operations can be applied to real-world problems across different domains.

## Use Case Index

| Use Case | File | Domain | Operations Used | Difficulty |
|---|---|---|---|---|
| Image Compression via SVD | image_compression_svd.md | Computer Vision | svd, svd_reconstruct, frobenius_norm | Intermediate |
| Anomaly Detection with Mahalanobis Distance | anomaly_detection.md | Data Science | standardize, covariance_matrix, matrix_inverse, pca | Intermediate |
| Neural Network Training Loop | neural_network_training.md | Deep Learning | matrix_multiply, relu, sigmoid, softmax, mse_loss, cross_entropy_loss, normalize | Advanced |
| Recommendation Systems via Matrix Factorization | recommendation_systems.md | Machine Learning | svd, correlation_matrix, least_squares | Intermediate |
| Portfolio Optimization | portfolio_optimization.md | Finance | covariance_matrix, matrix_inverse, eigenvalues, pca | Advanced |
| Natural Language Processing Primitives | natural_language_processing.md | NLP | softmax, cross_entropy_loss, kl_divergence, normalize | Intermediate |

## How to Use This Documentation

Each use case file is structured with the following sections:

- **Background**: Problem context and motivation for why the technique matters in practice.
- **Project Functions Used**: Which functions from the AI Calculator API are used and the role each plays.
- **Step-by-Step Explanation**: A detailed walkthrough with code snippets using the project API.
- **Expected Outputs**: What results to expect and how to interpret them.
- **Limitations and Real-World Considerations**: Where the simplified model breaks down and what production systems do differently.
- **References**: Foundational texts and papers for further reading.

## API Import Reference

All use cases use the following import structure:

```python
from src.operations.advanced import (
    svd,
    svd_reconstruct,
    frobenius_norm,
    covariance_matrix,
    matrix_inverse,
    pca,
    eigenvalues,
    kl_divergence,
)
from src.operations.activations import relu, sigmoid, softmax
from src.operations.losses import mse_loss, cross_entropy_loss
from src.operations.utils import normalize, standardize
```

## Difficulty Ratings

- **Beginner**: Requires only basic linear algebra knowledge. Single operations with straightforward interpretation.
- **Intermediate**: Requires understanding of matrix decompositions or statistical concepts. Combines two or more operations.
- **Advanced**: Requires domain-specific knowledge alongside mathematical proficiency. Involves multi-step workflows with nuanced interpretation.

## Domain Summary

| Domain | Number of Use Cases | Core Mathematical Themes |
|---|---|---|
| Computer Vision | 1 | Matrix decomposition, low-rank approximation |
| Data Science | 1 | Statistical distance, dimensionality reduction |
| Deep Learning | 1 | Linear algebra in optimization, activation functions, loss computation |
| Machine Learning | 1 | Collaborative filtering, matrix factorization |
| Finance | 1 | Covariance estimation, risk decomposition |
| NLP | 1 | Probability distributions, attention mechanism |
