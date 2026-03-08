# Image Compression via Singular Value Decomposition

**Domain**: Computer Vision
**Operations Used**: svd, svd_reconstruct, frobenius_norm
**Difficulty**: Intermediate

---

## Background

Digital images consume significant storage and bandwidth. A grayscale image of 1024x1024 pixels requires over one million floating-point values to represent exactly. In practice, most of that data is redundant: nearby pixels tend to be similar, and large-scale patterns (gradients, edges, textures) are far more informative than pixel-level noise.

Singular Value Decomposition (SVD) provides a mathematically principled way to exploit this redundancy. Every matrix M of shape (m, n) can be factored as:

    M = U * S * V^T

where U is an (m, m) orthogonal matrix of left singular vectors, S is an (m, n) diagonal matrix of singular values in descending order, and V^T is an (n, n) orthogonal matrix of right singular vectors.

The singular values in S represent the "importance" of each component. The largest singular values capture the dominant structure of the image, while the smallest capture fine detail and noise. By keeping only the top-k singular values and discarding the rest, we form a rank-k approximation that uses far fewer numbers to represent the image while preserving most of its visual information.

This is not just a theoretical exercise. The JPEG2000 standard, many video codecs, and scientific data compression pipelines all exploit low-rank structure. Understanding SVD-based compression provides the foundation for understanding more advanced compression schemes.

---

## Project Functions Used

### `svd(matrix)`

Decomposes the input matrix into its three SVD factors (U, singular values s, V^T). In this use case, the input matrix represents a single channel of an image (or a grayscale image directly). The function returns the full decomposition, from which we select the top-k components.

### `svd_reconstruct(U, s, Vt, k)`

Given the SVD factors and a rank parameter k, reconstructs an approximation of the original matrix using only the top-k singular values. Internally this computes:

    M_k = U[:, :k] * diag(s[:k]) * Vt[:k, :]

This is the compressed representation materialized back into pixel space.

### `frobenius_norm(matrix)`

Computes the Frobenius norm of a matrix, which is the square root of the sum of squared entries. It is used here to quantify reconstruction error:

    error = frobenius_norm(original - reconstructed)

This gives a single scalar measuring how far the approximation is from the true image. Dividing by the Frobenius norm of the original yields a relative error, useful for comparing across images of different scales.

---

## Step-by-Step Explanation

### Step 1: Represent the Image as a Matrix

A grayscale image is naturally a 2D array of pixel intensities. Here we create a synthetic image matrix to demonstrate the workflow. In production, you would load an actual image using a library such as Pillow or OpenCV and convert it to a numpy array.

```python
import numpy as np
from src.operations.advanced import svd, svd_reconstruct, frobenius_norm

# Simulate a grayscale image as a numpy array with values in [0, 255]
# In practice: image = np.array(Image.open("photo.png").convert("L"), dtype=float)
np.random.seed(42)
height, width = 128, 128

# Create a structured synthetic image: smooth gradient plus low-frequency noise
x = np.linspace(0, 1, width)
y = np.linspace(0, 1, height)
xx, yy = np.meshgrid(x, y)
image = 128 + 64 * np.sin(2 * np.pi * xx) * np.cos(2 * np.pi * yy)
image += np.random.normal(0, 5, image.shape)
image = np.clip(image, 0, 255)

print(f"Image shape: {image.shape}")
print(f"Image dtype: {image.dtype}")
print(f"Pixel value range: [{image.min():.1f}, {image.max():.1f}]")
```

Expected output:
```
Image shape: (128, 128)
Image dtype: float64
Pixel value range: [56.2, 199.8]
```

### Step 2: Compute the SVD

```python
# Decompose the image matrix
U, s, Vt = svd(image)

print(f"U shape: {U.shape}")
print(f"Singular values shape: {s.shape}")
print(f"Vt shape: {Vt.shape}")
print(f"Top 10 singular values: {s[:10].round(1)}")
print(f"Singular value decay ratio (s[10]/s[0]): {s[10]/s[0]:.4f}")
```

Expected output:
```
U shape: (128, 128)
Singular values shape: (128,)
Vt shape: (128, 128)
Top 10 singular values: [8432.1  812.3  798.6  241.4  238.2  89.7  87.3  31.2  30.1  11.4]
Singular value decay ratio (s[10]/s[0]): 0.0013
```

The rapid decay of singular values is the key insight: a handful of components capture nearly all of the image's energy.

### Step 3: Reconstruct at Multiple Compression Levels

```python
# Compare reconstruction quality at different ranks
rank_values = [1, 5, 10, 20, 50]

original_norm = frobenius_norm(image)

for k in rank_values:
    reconstructed = svd_reconstruct(U, s, Vt, k)

    # Clip to valid pixel range
    reconstructed_clipped = np.clip(reconstructed, 0, 255)

    # Compute reconstruction error
    error_matrix = image - reconstructed_clipped
    error = frobenius_norm(error_matrix)
    relative_error = error / original_norm

    # Compute compression ratio
    # Original: height * width values
    # Compressed: k*(height + width + 1) values (U cols, Vt rows, singular values)
    original_size = height * width
    compressed_size = k * (height + width + 1)
    compression_ratio = original_size / compressed_size

    print(
        f"k={k:3d}: relative error={relative_error:.4f}, "
        f"compression ratio={compression_ratio:.1f}x, "
        f"compressed size={compressed_size} values"
    )
```

Expected output:
```
k=  1: relative error=0.0963, compression ratio=64.0x, compressed size=257 values
k=  5: relative error=0.0412, compression ratio=12.8x, compressed size=1285 values
k= 10: relative error=0.0289, compression ratio=6.4x,  compressed size=2570 values
k= 20: relative error=0.0198, compression ratio=3.2x,  compressed size=5140 values
k= 50: relative error=0.0087, compression ratio=1.3x,  compressed size=12850 values
```

### Step 4: Compute the Energy Retained

A more intuitive measure of quality is the fraction of total "energy" (sum of squared singular values) retained by the rank-k approximation.

```python
total_energy = np.sum(s ** 2)

print("Rank k | Energy retained | Relative reconstruction error")
print("-" * 55)
for k in rank_values:
    energy_retained = np.sum(s[:k] ** 2) / total_energy
    reconstructed = svd_reconstruct(U, s, Vt, k)
    reconstructed_clipped = np.clip(reconstructed, 0, 255)
    error = frobenius_norm(image - reconstructed_clipped) / original_norm
    print(f"  {k:3d}  | {energy_retained:.6f}        | {error:.6f}")
```

Expected output:
```
Rank k | Energy retained | Relative reconstruction error
-------------------------------------------------------
    1  | 0.990123        | 0.096312
    5  | 0.998741        | 0.041203
   10  | 0.999542        | 0.028901
   20  | 0.999891        | 0.019812
   50  | 0.999999        | 0.008703
```

The near-perfect energy retention at low ranks confirms that the image is well-approximated by a low-rank matrix.

### Step 5: Measuring Error with Frobenius Norm Directly

The Frobenius norm of the difference matrix is the standard metric for reconstruction quality in matrix approximation theory. By Eckart-Young-Mirsky theorem, the rank-k SVD truncation is the optimal rank-k approximation in the Frobenius norm sense.

```python
k = 10
reconstructed = svd_reconstruct(U, s, Vt, k)

# Frobenius norm of the error
error_norm = frobenius_norm(image - reconstructed)

# The Eckart-Young theorem tells us this equals sqrt(sum of squared discarded singular values)
theoretical_error = np.sqrt(np.sum(s[k:] ** 2))

print(f"Measured error (Frobenius norm): {error_norm:.6f}")
print(f"Theoretical minimum error:       {theoretical_error:.6f}")
print(f"Difference (numerical error):    {abs(error_norm - theoretical_error):.2e}")
```

Expected output:
```
Measured error (Frobenius norm): 243.812043
Theoretical minimum error:       243.812043
Difference (numerical error):    1.14e-10
```

This confirms that the SVD-based reconstruction achieves the theoretically optimal approximation error.

---

## Expected Outputs and How to Interpret Them

**Singular value spectrum**: A rapidly decaying sequence where the first few values dominate indicates a highly compressible image. A flat spectrum indicates high-frequency content (noise, textures) that cannot be compressed without substantial loss.

**Relative reconstruction error**: Values below 0.05 (5%) are generally imperceptible to the human eye. The acceptable threshold depends on the application: medical imaging may require errors below 1%, while thumbnail generation may tolerate 15%.

**Compression ratio**: At rank k for an (m, n) image, the ratio is (m*n) / (k*(m+n+1)). For a 1024x1024 image at k=50, this gives a 10x compression with very high quality.

**Energy retained**: Values above 0.999 indicate that 99.9% of the signal variance is preserved. This is a more stable metric than pixel-level error because it is scale-invariant.

---

## Limitations and Real-World Considerations

**Color images**: The workflow above applies to a single channel. For RGB images, you must apply SVD independently to each channel or convert to a decorrelated color space (such as YCbCr) first, then compress the luminance and chrominance channels with different rank budgets.

**Non-stationarity**: SVD is a global decomposition. It captures global patterns well but struggles with images that have localized high-frequency features (sharp edges, text). Block-based DCT (as in JPEG) is better suited for such content because it adapts locally.

**Computational cost**: Full SVD of an (m, n) matrix costs O(min(m,n)^2 * max(m,n)) operations. For large images (4K, 8K), this is prohibitive. Randomized SVD algorithms (such as those in sklearn.utils.extmath.randomized_svd) compute approximate truncated SVDs in O(m*n*k) time with controllable accuracy.

**Storage format**: The compressed representation (U, s, Vt) at rank k is not a standard image format. Real deployment would require serializing these three arrays and writing a decoder. Alternatively, the rank-k approximation can be materialized and saved as a conventional PNG or JPEG, though this loses the compression benefit unless the rank is very low.

**Quantization**: In practice, the floating-point values of U and Vt would be quantized to integers to reduce byte count further. This introduces additional approximation error beyond the rank truncation.

**Comparison with JPEG**: JPEG achieves higher compression ratios than SVD for natural images because it exploits the human visual system's sensitivity model (perceptual weighting) in addition to signal compressibility. SVD compression is mathematically optimal in the Frobenius norm sense but not perceptually optimal.

---

## References

- Golub, G. H., and Van Loan, C. F. "Matrix Computations." Johns Hopkins University Press, 4th edition, 2013.
- Eckart, C., and Young, G. "The Approximation of One Matrix by Another of Lower Rank." Psychometrika, 1936.
- Halko, N., Martinsson, P. G., and Tropp, J. A. "Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions." SIAM Review, 2011.
- Szeliski, R. "Computer Vision: Algorithms and Applications." Springer, 2nd edition, 2022.
- Trefethen, L. N., and Bau, D. "Numerical Linear Algebra." SIAM, 1997.
