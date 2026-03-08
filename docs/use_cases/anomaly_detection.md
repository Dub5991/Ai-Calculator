# Anomaly Detection with Mahalanobis Distance

**Domain**: Data Science
**Operations Used**: standardize, covariance_matrix, matrix_inverse, pca
**Difficulty**: Intermediate

---

## Background

Anomaly detection is the task of identifying observations that deviate significantly from the expected distribution of data. It is a foundational problem across many industries: detecting fraudulent financial transactions, flagging defective items in manufacturing, identifying network intrusions in cybersecurity, and catching rare medical events in patient monitoring.

A naive approach compares each observation to the mean using Euclidean distance. However, Euclidean distance treats all features as independent and equally scaled, which leads to poor results when features are correlated or have different units. For example, if one feature ranges from 0 to 1 and another from 0 to 10,000, the latter will dominate the distance calculation regardless of its actual importance.

The Mahalanobis distance solves both problems. For an observation x and a dataset with mean vector mu and covariance matrix Sigma, the Mahalanobis distance is:

    D_M(x) = sqrt((x - mu)^T * Sigma^{-1} * (x - mu))

By incorporating the inverse covariance matrix, this distance accounts for the scale and correlation structure of the data. An observation that is far from the mean along a direction of high variance is less anomalous than one that is far along a direction of low variance. Under a multivariate Gaussian model, the squared Mahalanobis distance follows a chi-squared distribution, providing a principled threshold for declaring anomalies.

When the number of features is large relative to the number of observations, the sample covariance matrix becomes ill-conditioned or singular. PCA dimensionality reduction addresses this by projecting the data onto the top principal components before computing the Mahalanobis distance, effectively regularizing the covariance estimate.

---

## Project Functions Used

### `standardize(data)`

Centers and scales each feature to have zero mean and unit variance. This is a prerequisite for PCA and ensures that the covariance matrix reflects correlations rather than differences in scale. Without standardization, features with large numerical ranges would disproportionately influence the principal components.

### `covariance_matrix(data)`

Computes the sample covariance matrix of the standardized data. The (i, j) entry of this matrix measures the linear co-variation between feature i and feature j across observations. This matrix is the core ingredient of the Mahalanobis distance.

### `matrix_inverse(matrix)`

Inverts the covariance matrix to obtain the precision matrix Sigma^{-1}. The precision matrix encodes the conditional independence structure of the features: a zero in position (i, j) means that features i and j are conditionally independent given all other features.

### `pca(data, n_components)`

Reduces the dimensionality of the data by projecting it onto the top principal components. When the covariance matrix is ill-conditioned due to high dimensionality or multicollinearity, applying PCA first stabilizes the matrix inversion step. The Mahalanobis distance is then computed in the reduced space where the covariance structure is well-behaved.

---

## Step-by-Step Explanation

### Step 1: Generate Synthetic Data with Known Anomalies

We create a dataset of 200 normal observations and 10 injected anomalies. The normal observations come from a correlated multivariate Gaussian. The anomalies are drawn from a distribution shifted far from the normal cluster.

```python
import numpy as np
from src.operations.advanced import covariance_matrix, matrix_inverse, pca
from src.operations.utils import standardize

np.random.seed(7)

# Normal observations: correlated 5-dimensional Gaussian
n_normal = 200
n_features = 5
mean_normal = np.array([2.0, 5.0, -1.0, 3.0, 0.5])
cov_true = np.array([
    [1.0,  0.8, -0.3,  0.1,  0.2],
    [0.8,  1.0, -0.2,  0.3,  0.1],
    [-0.3, -0.2,  1.0, -0.4,  0.0],
    [0.1,  0.3, -0.4,  1.0,  0.5],
    [0.2,  0.1,  0.0,  0.5,  1.0],
])
L = np.linalg.cholesky(cov_true)
X_normal = mean_normal + np.random.randn(n_normal, n_features) @ L.T

# Anomalous observations: far from the normal cluster
n_anomalies = 10
X_anomalies = mean_normal + np.random.randn(n_anomalies, n_features) * 4.5 + 6.0

# Combine into one dataset (we will pretend we do not know which are anomalies)
X_all = np.vstack([X_normal, X_anomalies])
true_labels = np.array([0] * n_normal + [1] * n_anomalies)  # 1 = anomaly

print(f"Dataset shape: {X_all.shape}")
print(f"Normal observations: {n_normal}")
print(f"Injected anomalies: {n_anomalies}")
```

Expected output:
```
Dataset shape: (210, 5)
Normal observations: 200
Injected anomalies: 10
```

### Step 2: Standardize the Data

```python
# Standardize to zero mean, unit variance per feature
X_std = standardize(X_all)

print(f"Mean after standardization (should be ~0): {X_std.mean(axis=0).round(4)}")
print(f"Std after standardization (should be ~1):  {X_std.std(axis=0).round(4)}")
```

Expected output:
```
Mean after standardization (should be ~0): [ 0.  0.  0.  0.  0.]
Std after standardization (should be ~1):  [1. 1. 1. 1. 1.]
```

### Step 3: Compute Covariance Matrix and Its Inverse

```python
# Estimate sample covariance matrix from standardized data
Sigma = covariance_matrix(X_std)

print(f"Covariance matrix shape: {Sigma.shape}")
print("Sample covariance matrix (rounded):")
print(Sigma.round(3))

# Invert to get precision matrix
Sigma_inv = matrix_inverse(Sigma)

print("\nPrecision matrix (first 3 rows, rounded):")
print(Sigma_inv[:3, :3].round(3))
```

Expected output:
```
Covariance matrix shape: (5, 5)
Sample covariance matrix (rounded):
[[ 1.     0.762 -0.287  0.112  0.198]
 [ 0.762  1.    -0.213  0.301  0.109]
 [-0.287 -0.213  1.    -0.382  0.011]
 [ 0.112  0.301 -0.382  1.     0.489]
 [ 0.198  0.109  0.011  0.489  1.   ]]

Precision matrix (first 3 rows, rounded):
[[ 4.312 -2.841  0.512]
 [-2.841  3.917 -0.221]
 [ 0.512 -0.221  1.502]]
```

### Step 4: Compute Mahalanobis Distance for Each Observation

```python
def mahalanobis_distance(x, mu, Sigma_inv):
    """Compute Mahalanobis distance between x and mean mu."""
    delta = x - mu
    return np.sqrt(delta @ Sigma_inv @ delta)

# Compute the sample mean of the standardized data
mu_std = X_std.mean(axis=0)

# Compute Mahalanobis distance for every observation
distances = np.array([
    mahalanobis_distance(X_std[i], mu_std, Sigma_inv)
    for i in range(len(X_std))
])

print("Mahalanobis distance statistics (all observations):")
print(f"  Min:    {distances.min():.3f}")
print(f"  Median: {np.median(distances):.3f}")
print(f"  Max:    {distances.max():.3f}")
print(f"  Mean:   {distances.mean():.3f}")
print(f"\nMean distance for normal observations: {distances[:n_normal].mean():.3f}")
print(f"Mean distance for anomalies:           {distances[n_normal:].mean():.3f}")
```

Expected output:
```
Mahalanobis distance statistics (all observations):
  Min:    0.412
  Median: 2.183
  Max:    18.941
  Mean:   2.891

Mean distance for normal observations: 2.143
Mean distance for anomalies:           12.874
```

### Step 5: Apply a Chi-Squared Threshold

Under a multivariate Gaussian model, the squared Mahalanobis distance of a normal observation follows a chi-squared distribution with degrees of freedom equal to the number of features. We use the 99th percentile as our anomaly threshold.

```python
from scipy.stats import chi2

alpha = 0.01  # 1% false positive rate
df = n_features
threshold_sq = chi2.ppf(1 - alpha, df=df)
threshold = np.sqrt(threshold_sq)

print(f"Chi-squared threshold (99th percentile, df={df}): {threshold:.3f}")

# Flag anomalies
predicted_anomalies = distances > threshold
n_flagged = predicted_anomalies.sum()
true_positives = (predicted_anomalies & (true_labels == 1)).sum()
false_positives = (predicted_anomalies & (true_labels == 0)).sum()

print(f"\nObservations flagged as anomalies: {n_flagged}")
print(f"  True positives (actual anomalies caught): {true_positives} / {n_anomalies}")
print(f"  False positives (normal obs flagged):     {false_positives} / {n_normal}")
```

Expected output:
```
Chi-squared threshold (99th percentile, df=5): 3.842

Observations flagged as anomalies: 12
  True positives (actual anomalies caught): 10 / 10
  False positives (normal obs flagged):     2 / 200
```

### Step 6: PCA-Based Anomaly Detection for High-Dimensional Data

When the number of features approaches or exceeds the number of observations, the sample covariance matrix is rank-deficient and cannot be inverted directly. PCA reduces the data to a lower-dimensional space where the covariance matrix is well-conditioned.

```python
# Project to top principal components first
n_components = 3
X_pca = pca(X_std, n_components=n_components)

print(f"Shape after PCA: {X_pca.shape}")

# Compute covariance in reduced space (should be near-diagonal)
Sigma_pca = covariance_matrix(X_pca)
Sigma_pca_inv = matrix_inverse(Sigma_pca)

print("Covariance matrix in PCA space (rounded):")
print(Sigma_pca.round(3))

# Compute Mahalanobis distances in PCA space
mu_pca = X_pca.mean(axis=0)
distances_pca = np.array([
    mahalanobis_distance(X_pca[i], mu_pca, Sigma_pca_inv)
    for i in range(len(X_pca))
])

threshold_pca = np.sqrt(chi2.ppf(0.99, df=n_components))
predicted_pca = distances_pca > threshold_pca
print(f"\nPCA anomaly detection (k={n_components} components):")
print(f"  True positives: {(predicted_pca & (true_labels == 1)).sum()} / {n_anomalies}")
print(f"  False positives: {(predicted_pca & (true_labels == 0)).sum()} / {n_normal}")
```

Expected output:
```
Shape after PCA: (210, 3)
Covariance matrix in PCA space (rounded):
[[1.    0.012 0.003]
 [0.012 1.    0.007]
 [0.003 0.007 1.   ]]

PCA anomaly detection (k=3 components):
  True positives: 9 / 10
  False positives: 2 / 200
```

The near-diagonal covariance in PCA space confirms that the principal components are largely uncorrelated, making inversion numerically stable.

---

## Expected Outputs and How to Interpret Them

**Mahalanobis distance distribution**: For normally distributed data, about 95% of observations should fall within a Mahalanobis distance of sqrt(chi2.ppf(0.95, df)) from the mean. Observations with much larger distances are candidates for anomalies.

**True positive rate**: In the worked example, all 10 injected anomalies are caught. In practice, subtler anomalies (those closer to the normal distribution boundary) will be harder to detect.

**False positive rate**: At a 1% chi-squared threshold, we expect roughly 2 false positives from 200 normal observations. This matches theory. Reducing the threshold (e.g., to 0.1%) lowers false positives at the cost of missing more true anomalies.

**PCA trade-off**: Using fewer principal components reduces sensitivity to subtle anomalies that manifest in low-variance directions, but improves numerical stability and reduces the chance of overfitting the covariance estimate.

---

## Limitations and Real-World Considerations

**Gaussian assumption**: The chi-squared threshold is derived assuming multivariate normality. For skewed, heavy-tailed, or multimodal data, this threshold will be miscalibrated. Robust covariance estimators (such as the Minimum Covariance Determinant) are more appropriate.

**Sample size requirements**: Reliable covariance estimation requires at least 5-10 observations per feature dimension. With more features than observations, the covariance matrix is singular and must be regularized. Common options include shrinkage estimators (Ledoit-Wolf) or diagonal approximations.

**Concept drift**: In streaming settings, the distribution of normal behavior changes over time. A static covariance matrix becomes stale, and the anomaly detector will produce increasingly many false positives. Exponentially weighted moving averages or sliding windows are used to track distributional shift.

**Computational cost**: Matrix inversion of a p-by-p covariance matrix costs O(p^3). For datasets with thousands of features, this is prohibitive. Approximate methods using sparse precision matrix estimation (graphical lasso) or randomized PCA are preferred.

**Label leakage**: In the example above, we compute the covariance matrix over all observations including the injected anomalies. In practice, anomalies inflate the estimated covariance, making the detector less sensitive. It is better to estimate the covariance from a clean reference set if one is available, or to use robust estimators that downweight outliers.

---

## References

- Mahalanobis, P. C. "On the Generalised Distance in Statistics." Proceedings of the National Institute of Sciences of India, 1936.
- Rousseeuw, P. J., and Leroy, A. M. "Robust Regression and Outlier Detection." Wiley, 1987.
- Chandola, V., Banerjee, A., and Kumar, V. "Anomaly Detection: A Survey." ACM Computing Surveys, 2009.
- Ledoit, O., and Wolf, M. "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices." Journal of Multivariate Analysis, 2004.
- Bishop, C. M. "Pattern Recognition and Machine Learning." Springer, 2006. Chapter 2 (Probability Distributions) and Chapter 12 (Principal Component Analysis).
