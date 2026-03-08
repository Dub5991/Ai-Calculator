"""Structured AI/ML concept definitions for the learning module."""

_CONCEPTS = {
    "relu": {
        "title": "ReLU (Rectified Linear Unit)",
        "category": "activations",
        "summary": "ReLU is the most widely used activation function in deep learning. It outputs the input directly if it is positive, and zero otherwise, introducing non-linearity while avoiding vanishing gradients.",
        "formula": "f(x) = max(0, x)",
        "properties": [
            "Non-saturating for positive inputs",
            "Computationally efficient",
            "Causes dying ReLU problem for negative inputs",
            "Not differentiable at x=0",
        ],
        "common_uses": [
            "Hidden layers of deep neural networks",
            "Convolutional neural networks",
            "Feed-forward networks",
        ],
        "related": ["leaky_relu", "elu", "selu", "gelu"],
    },
    "sigmoid": {
        "title": "Sigmoid",
        "category": "activations",
        "summary": "The sigmoid function squashes any real number into the range (0, 1), making it useful for binary classification output layers and gates in recurrent networks.",
        "formula": "f(x) = 1 / (1 + exp(-x))",
        "properties": [
            "Output range (0, 1)",
            "Smooth and differentiable everywhere",
            "Prone to vanishing gradients for large |x|",
            "Outputs not zero-centered",
        ],
        "common_uses": [
            "Binary classification output layer",
            "LSTM and GRU gates",
            "Probability estimation",
        ],
        "related": ["tanh", "softmax", "relu"],
    },
    "tanh": {
        "title": "Tanh (Hyperbolic Tangent)",
        "category": "activations",
        "summary": "Tanh is an S-shaped activation function that maps inputs to the range (-1, 1). It is zero-centered, which makes optimization easier compared to sigmoid.",
        "formula": "f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))",
        "properties": [
            "Output range (-1, 1)",
            "Zero-centered outputs",
            "Still suffers from vanishing gradients",
            "Smooth and differentiable everywhere",
        ],
        "common_uses": [
            "Recurrent neural networks",
            "Hidden layers when zero-centering is needed",
            "Encoder-decoder architectures",
        ],
        "related": ["sigmoid", "relu", "gelu"],
    },
    "softmax": {
        "title": "Softmax",
        "category": "activations",
        "summary": "Softmax converts a vector of raw scores into a probability distribution where all values sum to 1. It is the standard output activation for multi-class classification.",
        "formula": "f(x_i) = exp(x_i) / sum(exp(x_j) for j in 1..K)",
        "properties": [
            "Outputs sum to 1",
            "Amplifies differences between inputs (via exponentiation)",
            "Numerically unstable without log-sum-exp trick",
            "Not suitable for multi-label classification",
        ],
        "common_uses": [
            "Multi-class classification output layer",
            "Attention mechanisms",
            "Language model token probabilities",
        ],
        "related": ["sigmoid", "cross_entropy", "kl_divergence"],
    },
    "leaky_relu": {
        "title": "Leaky ReLU",
        "category": "activations",
        "summary": "Leaky ReLU addresses the dying ReLU problem by allowing a small, non-zero gradient for negative inputs. The negative slope is a hyperparameter, typically 0.01.",
        "formula": "f(x) = x if x > 0 else alpha * x  (alpha typically 0.01)",
        "properties": [
            "Never fully saturates",
            "Avoids the dying ReLU problem",
            "Alpha is a hyperparameter that must be chosen",
            "Computationally cheap",
        ],
        "common_uses": [
            "Deep networks where dying ReLU is a concern",
            "Generative adversarial networks (discriminator)",
            "Image processing networks",
        ],
        "related": ["relu", "elu", "selu"],
    },
    "gelu": {
        "title": "GELU (Gaussian Error Linear Unit)",
        "category": "activations",
        "summary": "GELU weights inputs by their percentile under a Gaussian distribution, providing a smooth, probabilistic gating effect. It is the default activation in transformer models like BERT and GPT.",
        "formula": "f(x) = x * Phi(x)  where Phi is the Gaussian CDF",
        "properties": [
            "Smooth and differentiable",
            "Non-monotonic for small negative values",
            "Stochastic interpretation",
            "Performs well on NLP tasks",
        ],
        "common_uses": [
            "Transformer architectures (BERT, GPT)",
            "Large language models",
            "Feed-forward layers in attention-based models",
        ],
        "related": ["relu", "swish", "mish", "tanh"],
    },
    "swish": {
        "title": "Swish",
        "category": "activations",
        "summary": "Swish is a self-gated activation function discovered via neural architecture search. It is smooth and non-monotonic, often outperforming ReLU on deep networks.",
        "formula": "f(x) = x * sigmoid(x) = x / (1 + exp(-x))",
        "properties": [
            "Smooth and non-monotonic",
            "Unbounded above, bounded below",
            "Self-gated (no additional parameters needed)",
            "Slightly more expensive than ReLU",
        ],
        "common_uses": [
            "EfficientNet and MobileNet architectures",
            "Deep classification networks",
            "Replacing ReLU in ResNet-style models",
        ],
        "related": ["gelu", "mish", "relu", "sigmoid"],
    },
    "elu": {
        "title": "ELU (Exponential Linear Unit)",
        "category": "activations",
        "summary": "ELU uses an exponential function for negative inputs, allowing the mean activations to be closer to zero. This can speed up learning compared to ReLU.",
        "formula": "f(x) = x if x >= 0 else alpha * (exp(x) - 1)",
        "properties": [
            "Smooth for all values of x",
            "Mean activations closer to zero",
            "Saturates for large negative inputs",
            "Requires computation of exp() for negative inputs",
        ],
        "common_uses": [
            "Deep networks sensitive to mean activation bias",
            "Alternative to batch normalization",
            "Classification and regression deep models",
        ],
        "related": ["relu", "selu", "leaky_relu"],
    },
    "selu": {
        "title": "SELU (Scaled Exponential Linear Unit)",
        "category": "activations",
        "summary": "SELU is a scaled version of ELU with fixed constants that enable self-normalizing neural networks. When used with lecun_normal initialization, networks maintain zero mean and unit variance through layers.",
        "formula": "f(x) = lambda * (x if x > 0 else alpha * (exp(x) - 1))  with fixed lambda and alpha",
        "properties": [
            "Self-normalizing property",
            "Fixed hyperparameters (lambda=1.0507, alpha=1.6733)",
            "Requires lecun_normal weight initialization",
            "Makes batch normalization unnecessary",
        ],
        "common_uses": [
            "Self-normalizing networks",
            "Fully connected deep networks",
            "When batch normalization is not desired",
        ],
        "related": ["elu", "relu", "normalization"],
    },
    "mish": {
        "title": "Mish",
        "category": "activations",
        "summary": "Mish is a smooth, non-monotonic activation function that combines properties of Swish and Tanh. It has shown strong empirical performance on object detection tasks.",
        "formula": "f(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))",
        "properties": [
            "Smooth and non-monotonic",
            "Unbounded above, bounded below (approximately -0.31)",
            "More expensive to compute than ReLU or Swish",
            "Strong empirical performance on detection tasks",
        ],
        "common_uses": [
            "YOLOv4 object detection",
            "Image classification networks",
            "Alternative to Swish in dense architectures",
        ],
        "related": ["swish", "gelu", "relu", "tanh"],
    },
    "mse": {
        "title": "Mean Squared Error (MSE)",
        "category": "loss_functions",
        "summary": "MSE is the average of the squared differences between predictions and targets. It penalizes large errors heavily due to squaring and is the most common loss for regression tasks.",
        "formula": "L = (1/n) * sum((y_pred - y_true)^2)",
        "properties": [
            "Always non-negative",
            "Penalizes outliers heavily",
            "Differentiable everywhere",
            "Sensitive to scale of the target variable",
        ],
        "common_uses": [
            "Regression problems",
            "Autoencoders reconstruction loss",
            "Signal reconstruction",
        ],
        "related": ["mae", "huber", "mse"],
    },
    "mae": {
        "title": "Mean Absolute Error (MAE)",
        "category": "loss_functions",
        "summary": "MAE is the average of the absolute differences between predictions and targets. It is more robust to outliers than MSE because it does not square the errors.",
        "formula": "L = (1/n) * sum(|y_pred - y_true|)",
        "properties": [
            "Robust to outliers",
            "Not differentiable at zero",
            "Gradient has constant magnitude (unlike MSE)",
            "Provides median-based predictions",
        ],
        "common_uses": [
            "Regression with outlier-heavy data",
            "Financial prediction",
            "Robust regression tasks",
        ],
        "related": ["mse", "huber"],
    },
    "cross_entropy": {
        "title": "Cross-Entropy Loss",
        "category": "loss_functions",
        "summary": "Cross-entropy measures the difference between two probability distributions. In classification, it penalizes confident wrong predictions very heavily and is the standard loss for classification.",
        "formula": "L = -sum(y_true * log(y_pred))",
        "properties": [
            "Derived from maximum likelihood estimation",
            "Penalizes confident wrong predictions heavily",
            "Combined with softmax for stability (log-sum-exp trick)",
            "Binary variant for binary classification",
        ],
        "common_uses": [
            "Multi-class classification",
            "Language modeling",
            "Binary classification (binary cross-entropy)",
        ],
        "related": ["kl_divergence", "softmax", "sigmoid"],
    },
    "huber": {
        "title": "Huber Loss",
        "category": "loss_functions",
        "summary": "Huber loss combines the best properties of MSE and MAE. It behaves like MSE for small errors and like MAE for large errors, making it robust to outliers while remaining differentiable.",
        "formula": "L = 0.5 * (y - f(x))^2  if |y - f(x)| <= delta  else  delta * (|y - f(x)| - 0.5 * delta)",
        "properties": [
            "Robust to outliers (like MAE)",
            "Differentiable everywhere (like MSE)",
            "Delta hyperparameter controls the transition",
            "Smooth loss landscape",
        ],
        "common_uses": [
            "Regression with occasional outliers",
            "Reinforcement learning (DQN temporal difference loss)",
            "Object detection bounding box regression",
        ],
        "related": ["mse", "mae"],
    },
    "hinge": {
        "title": "Hinge Loss",
        "category": "loss_functions",
        "summary": "Hinge loss is used for training Support Vector Machines (SVMs). It enforces a margin between classes and only penalizes predictions that are incorrect or within the margin.",
        "formula": "L = max(0, 1 - y_true * y_pred)",
        "properties": [
            "Enforces a maximum-margin decision boundary",
            "Not differentiable at the hinge point",
            "Sparsely activated (zero loss outside margin)",
            "Used with labels in {-1, +1}",
        ],
        "common_uses": [
            "Support Vector Machines",
            "Binary classification with large margins",
            "Structured prediction tasks",
        ],
        "related": ["cross_entropy", "mse"],
    },
    "kl_divergence": {
        "title": "KL Divergence (Kullback-Leibler Divergence)",
        "category": "loss_functions",
        "summary": "KL divergence measures how one probability distribution differs from a reference distribution. It is asymmetric and is used as a loss in variational autoencoders and knowledge distillation.",
        "formula": "KL(P || Q) = sum(P(x) * log(P(x) / Q(x)))",
        "properties": [
            "Asymmetric: KL(P||Q) != KL(Q||P)",
            "Always non-negative (Gibbs inequality)",
            "Zero if and only if P equals Q",
            "Used in variational inference",
        ],
        "common_uses": [
            "Variational Autoencoders (VAE) regularization term",
            "Knowledge distillation",
            "Reinforcement learning policy optimization",
        ],
        "related": ["cross_entropy", "softmax"],
    },
    "svd": {
        "title": "Singular Value Decomposition (SVD)",
        "category": "decompositions",
        "summary": "SVD factorizes any matrix into three matrices U, S, V^T where S is diagonal with non-negative singular values. It is fundamental to PCA, low-rank approximation, and many numerical algorithms.",
        "formula": "A = U * S * V^T",
        "properties": [
            "Exists for any real or complex matrix",
            "Singular values are non-negative and ordered",
            "U and V are orthogonal matrices",
            "Provides the best low-rank approximation (Eckart-Young theorem)",
        ],
        "common_uses": [
            "Principal Component Analysis",
            "Recommender systems (matrix factorization)",
            "Image compression",
            "Pseudoinverse computation",
        ],
        "related": ["pca", "eigenvalues", "matrix_inverse"],
    },
    "eigenvalues": {
        "title": "Eigenvalues and Eigenvectors",
        "category": "decompositions",
        "summary": "An eigenvector of a matrix A is a nonzero vector that only scales under the transformation A. The scaling factor is the corresponding eigenvalue. They reveal the intrinsic structure of linear transformations.",
        "formula": "A * v = lambda * v  (lambda is eigenvalue, v is eigenvector)",
        "properties": [
            "Only defined for square matrices",
            "Symmetric matrices have real eigenvalues and orthogonal eigenvectors",
            "Eigenvalues of a triangular matrix are its diagonal entries",
            "Sum of eigenvalues equals the trace; product equals the determinant",
        ],
        "common_uses": [
            "PCA (eigenvectors of covariance matrix)",
            "Stability analysis of dynamical systems",
            "Google PageRank (dominant eigenvector)",
            "Spectral clustering",
        ],
        "related": ["svd", "pca", "determinant", "covariance"],
    },
    "pca": {
        "title": "Principal Component Analysis (PCA)",
        "category": "decompositions",
        "summary": "PCA finds the orthogonal directions of maximum variance in data. It reduces dimensionality by projecting data onto the top principal components, which are eigenvectors of the covariance matrix.",
        "formula": "C = (1/(n-1)) * X^T * X,  then eigen-decompose C",
        "properties": [
            "Linear dimensionality reduction",
            "Components are orthogonal by construction",
            "Maximizes variance preserved in projection",
            "Sensitive to feature scaling",
        ],
        "common_uses": [
            "Dimensionality reduction before classification",
            "Noise reduction",
            "Visualization of high-dimensional data",
            "Feature extraction",
        ],
        "related": ["svd", "eigenvalues", "covariance", "standardization"],
    },
    "qr": {
        "title": "QR Decomposition",
        "category": "decompositions",
        "summary": "QR decomposition factors a matrix into an orthogonal matrix Q and an upper triangular matrix R. It is used to solve linear least squares problems and is numerically more stable than normal equations.",
        "formula": "A = Q * R",
        "properties": [
            "Q is orthogonal (Q^T * Q = I)",
            "R is upper triangular",
            "More numerically stable than solving normal equations",
            "Used in eigenvalue algorithms (QR algorithm)",
        ],
        "common_uses": [
            "Solving linear least squares",
            "Eigenvalue computation (QR algorithm)",
            "Gram-Schmidt orthogonalization",
            "Signal processing",
        ],
        "related": ["svd", "cholesky", "matrix_inverse"],
    },
    "cholesky": {
        "title": "Cholesky Decomposition",
        "category": "decompositions",
        "summary": "Cholesky decomposition factors a symmetric positive definite matrix into a lower triangular matrix times its transpose. It is twice as efficient as LU decomposition for such matrices.",
        "formula": "A = L * L^T  (L is lower triangular)",
        "properties": [
            "Only applicable to symmetric positive definite matrices",
            "About twice as fast as LU decomposition",
            "Numerically stable",
            "L is unique if A is positive definite",
        ],
        "common_uses": [
            "Solving linear systems with SPD matrices",
            "Gaussian process regression (kernel matrix inversion)",
            "Monte Carlo simulation (sampling correlated normals)",
            "Kalman filter",
        ],
        "related": ["qr", "svd", "matrix_inverse", "covariance"],
    },
    "matrix_inverse": {
        "title": "Matrix Inverse",
        "category": "linear_algebra",
        "summary": "The inverse of a square matrix A is the matrix A^-1 such that A * A^-1 = I. Only square non-singular matrices have inverses. Computing the inverse is expensive; solving linear systems is preferred in practice.",
        "formula": "A * A^-1 = A^-1 * A = I",
        "properties": [
            "Only exists for square non-singular matrices",
            "Computationally expensive: O(n^3)",
            "Numerical errors accumulate for ill-conditioned matrices",
            "Rarely computed explicitly; linear solvers are preferred",
        ],
        "common_uses": [
            "Ordinary least squares formula (X^T X)^-1 X^T y",
            "Computing the pseudoinverse",
            "Theoretical derivations",
            "Small systems where direct computation is feasible",
        ],
        "related": ["svd", "cholesky", "qr", "determinant"],
    },
    "determinant": {
        "title": "Determinant",
        "category": "linear_algebra",
        "summary": "The determinant is a scalar value that encodes information about a square matrix. It represents the signed volume scaling factor of the linear transformation, and equals zero if and only if the matrix is singular.",
        "formula": "det(A) for 2x2: a*d - b*c",
        "properties": [
            "Zero determinant means the matrix is singular (non-invertible)",
            "det(A*B) = det(A) * det(B)",
            "det(A^T) = det(A)",
            "Product of eigenvalues equals the determinant",
        ],
        "common_uses": [
            "Checking matrix invertibility",
            "Change of variables in integration (Jacobian)",
            "Cramer's rule for small linear systems",
            "Eigenvector computation via characteristic polynomial",
        ],
        "related": ["matrix_inverse", "eigenvalues"],
    },
    "gradient_descent": {
        "title": "Gradient Descent",
        "category": "optimization",
        "summary": "Gradient descent is an iterative optimization algorithm that minimizes a loss function by moving parameters in the direction opposite to the gradient. It is the foundation of all neural network training.",
        "formula": "theta = theta - lr * grad(L(theta))",
        "properties": [
            "Converges to a local minimum for non-convex problems",
            "Guaranteed global minimum for convex problems",
            "Learning rate is a critical hyperparameter",
            "Variants: SGD, mini-batch, momentum, Adam",
        ],
        "common_uses": [
            "Training neural networks",
            "Logistic regression",
            "Linear regression",
            "Any differentiable optimization problem",
        ],
        "related": ["backpropagation", "normalization", "standardization"],
    },
    "backpropagation": {
        "title": "Backpropagation",
        "category": "optimization",
        "summary": "Backpropagation is an efficient algorithm for computing gradients of the loss with respect to all parameters in a neural network using the chain rule of calculus.",
        "formula": "dL/dW_i = dL/da_i * da_i/dW_i  (chain rule applied layer by layer)",
        "properties": [
            "Applies the chain rule of calculus",
            "Complexity is proportional to forward pass",
            "Enables training of deep networks",
            "Requires storing intermediate activations",
        ],
        "common_uses": [
            "Training all types of neural networks",
            "Automatic differentiation frameworks",
            "Gradient-based hyperparameter optimization",
        ],
        "related": ["gradient_descent", "relu", "cross_entropy"],
    },
    "normalization": {
        "title": "Normalization",
        "category": "optimization",
        "summary": "Normalization scales values to a fixed range, typically [0, 1] or [-1, 1]. It ensures that different features contribute equally to gradient updates and speeds up training.",
        "formula": "x_norm = (x - x_min) / (x_max - x_min)",
        "properties": [
            "Maps values to a fixed range",
            "Sensitive to outliers (min and max are affected)",
            "Does not change the distribution shape",
            "Should be fit only on training data",
        ],
        "common_uses": [
            "Preprocessing image pixel values",
            "Preparing features for distance-based algorithms",
            "Input normalization for neural networks",
        ],
        "related": ["standardization", "gradient_descent", "pca"],
    },
    "standardization": {
        "title": "Standardization (Z-score Normalization)",
        "category": "statistics",
        "summary": "Standardization transforms data to have zero mean and unit variance. It is more robust than min-max normalization when the data contains outliers or follows a Gaussian distribution.",
        "formula": "x_std = (x - mean) / std",
        "properties": [
            "Results in zero mean and unit variance",
            "Not bounded to a fixed range",
            "More robust to outliers than min-max normalization",
            "Preserves the shape of the original distribution",
        ],
        "common_uses": [
            "Preprocessing for SVM and logistic regression",
            "PCA input preprocessing",
            "Neural network weight initialization compatibility",
        ],
        "related": ["normalization", "pca", "covariance"],
    },
    "covariance": {
        "title": "Covariance",
        "category": "statistics",
        "summary": "Covariance measures the degree to which two variables change together. A positive covariance means they tend to move in the same direction; negative means they move in opposite directions.",
        "formula": "Cov(X, Y) = E[(X - mu_X)(Y - mu_Y)]",
        "properties": [
            "Cov(X, X) = Var(X)",
            "Symmetric: Cov(X, Y) = Cov(Y, X)",
            "Scale-dependent (not normalized)",
            "Covariance matrix is symmetric and positive semi-definite",
        ],
        "common_uses": [
            "PCA (covariance matrix decomposition)",
            "Portfolio optimization in finance",
            "Multivariate Gaussian distributions",
            "Understanding feature relationships",
        ],
        "related": ["correlation", "pca", "standardization", "eigenvalues"],
    },
    "correlation": {
        "title": "Pearson Correlation",
        "category": "statistics",
        "summary": "Correlation is the normalized version of covariance, ranging from -1 to 1. It measures the strength and direction of the linear relationship between two variables.",
        "formula": "r = Cov(X, Y) / (std(X) * std(Y))",
        "properties": [
            "Range: -1 to +1",
            "r = 1 means perfect positive linear relationship",
            "r = 0 does not imply independence",
            "Scale-invariant unlike covariance",
        ],
        "common_uses": [
            "Feature selection (removing highly correlated features)",
            "Exploratory data analysis",
            "Evaluating prediction quality",
            "Financial time series analysis",
        ],
        "related": ["covariance", "standardization", "pca"],
    },
}


def get_concept(key):
    """Return the concept dictionary for the given key, raising KeyError if not found."""
    if key not in _CONCEPTS:
        raise KeyError("Concept not found: {}".format(key))
    return _CONCEPTS[key]


def search_concepts(query):
    """Search concepts case-insensitively across title, summary, and category fields."""
    query_lower = query.lower()
    results = []
    for key, concept in _CONCEPTS.items():
        if (
            query_lower in concept["title"].lower()
            or query_lower in concept["summary"].lower()
            or query_lower in concept["category"].lower()
        ):
            result = dict(concept)
            result["key"] = key
            results.append(result)
    return results


def list_by_category(category):
    """Return all concepts belonging to the specified category."""
    results = []
    for key, concept in _CONCEPTS.items():
        if concept["category"] == category:
            result = dict(concept)
            result["key"] = key
            results.append(result)
    return results


def all_categories():
    """Return a sorted list of all unique category names."""
    return sorted(set(concept["category"] for concept in _CONCEPTS.values()))
