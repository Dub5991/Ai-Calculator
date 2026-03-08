"""Quiz questions for the AI/ML learning module."""

import random

_QUESTIONS = [
    # linear_algebra - beginner
    {
        "id": 1,
        "category": "linear_algebra",
        "difficulty": "beginner",
        "question": "What does it mean for a matrix to be singular?",
        "options": [
            "It has a determinant of zero and cannot be inverted",
            "It is a 1x1 matrix",
            "All its entries are the same",
            "It has more rows than columns",
        ],
        "answer": 0,
        "explanation": "A singular matrix has a determinant of zero, meaning it maps some nonzero vector to the zero vector and therefore cannot be inverted.",
    },
    {
        "id": 2,
        "category": "linear_algebra",
        "difficulty": "beginner",
        "question": "What is the identity matrix?",
        "options": [
            "A matrix with all zeros",
            "A matrix with ones on the diagonal and zeros elsewhere",
            "A matrix whose rows sum to one",
            "A matrix that is its own transpose",
        ],
        "answer": 1,
        "explanation": "The identity matrix I has ones on the main diagonal and zeros everywhere else. Multiplying any matrix A by I returns A unchanged.",
    },
    {
        "id": 3,
        "category": "linear_algebra",
        "difficulty": "beginner",
        "question": "What is the transpose of a matrix?",
        "options": [
            "The matrix with all signs flipped",
            "The matrix obtained by swapping rows and columns",
            "The inverse of the matrix",
            "The matrix multiplied by -1",
        ],
        "answer": 1,
        "explanation": "The transpose A^T is formed by turning the rows of A into columns (and vice versa). The element at position (i,j) in A^T equals the element at (j,i) in A.",
    },
    {
        "id": 4,
        "category": "linear_algebra",
        "difficulty": "intermediate",
        "question": "What is the rank of a matrix?",
        "options": [
            "The number of rows in the matrix",
            "The largest eigenvalue",
            "The number of linearly independent rows (or columns)",
            "The value of the determinant",
        ],
        "answer": 2,
        "explanation": "The rank is the dimension of the column space (or equivalently, the row space). It equals the number of linearly independent rows or columns.",
    },
    {
        "id": 5,
        "category": "linear_algebra",
        "difficulty": "intermediate",
        "question": "For a 3x3 matrix A, det(2A) equals?",
        "options": [
            "2 * det(A)",
            "4 * det(A)",
            "6 * det(A)",
            "8 * det(A)",
        ],
        "answer": 3,
        "explanation": "For an n x n matrix, det(cA) = c^n * det(A). With n=3 and c=2, det(2A) = 2^3 * det(A) = 8 * det(A).",
    },
    {
        "id": 6,
        "category": "linear_algebra",
        "difficulty": "advanced",
        "question": "The pseudoinverse A+ of a matrix A can be computed using SVD as:",
        "options": [
            "A+ = V * S * U^T",
            "A+ = U^T * S^-1 * V",
            "A+ = V * S^+ * U^T",
            "A+ = U * S * V^T",
        ],
        "answer": 2,
        "explanation": "Given A = U S V^T, the Moore-Penrose pseudoinverse is A+ = V S+ U^T, where S+ replaces each nonzero singular value with its reciprocal.",
    },
    # activations - beginner
    {
        "id": 7,
        "category": "activations",
        "difficulty": "beginner",
        "question": "What does the ReLU activation function output for a negative input?",
        "options": [
            "The input value unchanged",
            "Zero",
            "The absolute value of the input",
            "A small negative value",
        ],
        "answer": 1,
        "explanation": "ReLU (Rectified Linear Unit) is defined as max(0, x). For any negative input, it outputs zero.",
    },
    {
        "id": 8,
        "category": "activations",
        "difficulty": "beginner",
        "question": "What is the output range of the sigmoid activation function?",
        "options": [
            "(-infinity, +infinity)",
            "(-1, 1)",
            "(0, 1)",
            "[0, +infinity)",
        ],
        "answer": 2,
        "explanation": "The sigmoid function f(x) = 1 / (1 + exp(-x)) outputs values strictly between 0 and 1 for all finite inputs.",
    },
    {
        "id": 9,
        "category": "activations",
        "difficulty": "beginner",
        "question": "Which activation function is commonly used in the output layer of a multi-class classifier?",
        "options": [
            "ReLU",
            "Sigmoid",
            "Softmax",
            "Tanh",
        ],
        "answer": 2,
        "explanation": "Softmax converts raw scores (logits) into a probability distribution over classes, with all outputs summing to 1. This makes it ideal for multi-class classification output layers.",
    },
    {
        "id": 10,
        "category": "activations",
        "difficulty": "intermediate",
        "question": "What is the 'dying ReLU' problem?",
        "options": [
            "ReLU gradients explode for large positive inputs",
            "Neurons get stuck outputting zero because their weights push all inputs negative",
            "ReLU cannot be used in the final layer",
            "ReLU outputs are unbounded, causing numerical instability",
        ],
        "answer": 1,
        "explanation": "If a neuron's weights are updated such that all inputs to it become negative, ReLU always outputs zero and the gradient is also zero, so the weights never update again. The neuron is said to have 'died'.",
    },
    {
        "id": 11,
        "category": "activations",
        "difficulty": "intermediate",
        "question": "Which activation function was specifically designed for transformer architectures and approximates x * Phi(x)?",
        "options": [
            "Swish",
            "GELU",
            "Mish",
            "SELU",
        ],
        "answer": 1,
        "explanation": "GELU (Gaussian Error Linear Unit) weights inputs by their Gaussian CDF value, giving f(x) = x * Phi(x). It is the default in BERT, GPT, and most modern transformers.",
    },
    {
        "id": 12,
        "category": "activations",
        "difficulty": "advanced",
        "question": "SELU achieves self-normalization when combined with which weight initialization scheme?",
        "options": [
            "He (Kaiming) initialization",
            "Xavier (Glorot) initialization",
            "LeCun normal initialization",
            "Orthogonal initialization",
        ],
        "answer": 2,
        "explanation": "SELU requires LeCun normal initialization (normal distribution with mean 0 and variance 1/fan_in) to preserve the self-normalizing property across layers.",
    },
    # loss_functions - beginner
    {
        "id": 13,
        "category": "loss_functions",
        "difficulty": "beginner",
        "question": "Which loss function is most commonly used for regression problems?",
        "options": [
            "Cross-Entropy",
            "Hinge Loss",
            "Mean Squared Error",
            "KL Divergence",
        ],
        "answer": 2,
        "explanation": "Mean Squared Error (MSE) is the standard loss for regression. It penalizes the squared difference between predictions and true values.",
    },
    {
        "id": 14,
        "category": "loss_functions",
        "difficulty": "beginner",
        "question": "Cross-entropy loss is defined as:",
        "options": [
            "-sum(y_true * log(y_pred))",
            "sum((y_true - y_pred)^2)",
            "sum(|y_true - y_pred|)",
            "max(0, 1 - y_true * y_pred)",
        ],
        "answer": 0,
        "explanation": "Cross-entropy L = -sum(y_true * log(y_pred)) penalizes confident wrong predictions and is the standard loss for classification tasks.",
    },
    {
        "id": 15,
        "category": "loss_functions",
        "difficulty": "beginner",
        "question": "Which loss function is more robust to outliers: MSE or MAE?",
        "options": [
            "MSE, because it squares errors",
            "MAE, because it does not square errors",
            "They are equally robust",
            "Neither is robust to outliers",
        ],
        "answer": 1,
        "explanation": "MAE (Mean Absolute Error) is more robust because large errors are only penalized linearly. MSE squares errors, so outliers contribute disproportionately to the loss.",
    },
    {
        "id": 16,
        "category": "loss_functions",
        "difficulty": "intermediate",
        "question": "Huber loss behaves like which other loss for small errors (|error| <= delta)?",
        "options": [
            "MAE",
            "Hinge loss",
            "MSE",
            "KL divergence",
        ],
        "answer": 2,
        "explanation": "For errors smaller than delta, Huber loss uses the MSE formula (0.5 * error^2). For larger errors it switches to a linear (MAE-like) penalty.",
    },
    {
        "id": 17,
        "category": "loss_functions",
        "difficulty": "intermediate",
        "question": "KL divergence KL(P || Q) equals zero if and only if:",
        "options": [
            "P and Q have the same mean",
            "P and Q are identical distributions",
            "Q is a uniform distribution",
            "Both P and Q are Gaussian",
        ],
        "answer": 1,
        "explanation": "By the Gibbs inequality, KL(P || Q) >= 0, with equality if and only if P and Q are the same distribution everywhere.",
    },
    {
        "id": 18,
        "category": "loss_functions",
        "difficulty": "advanced",
        "question": "Hinge loss is typically used with target labels in what format?",
        "options": [
            "{0, 1}",
            "{-1, +1}",
            "[0, 1] (probabilities)",
            "One-hot vectors",
        ],
        "answer": 1,
        "explanation": "Hinge loss L = max(0, 1 - y * f(x)) is defined for labels y in {-1, +1}. Multiplying the prediction by the label ensures correct classifications produce non-positive arguments to max.",
    },
    # optimization - beginner
    {
        "id": 19,
        "category": "optimization",
        "difficulty": "beginner",
        "question": "In gradient descent, parameters are updated by moving in which direction?",
        "options": [
            "The direction of the gradient",
            "The direction opposite to the gradient",
            "A random direction",
            "The direction of the second derivative",
        ],
        "answer": 1,
        "explanation": "The gradient points in the direction of steepest increase of the loss. By moving opposite to the gradient, we reduce the loss. The update is: theta = theta - lr * gradient.",
    },
    {
        "id": 20,
        "category": "optimization",
        "difficulty": "beginner",
        "question": "What does the learning rate control in gradient descent?",
        "options": [
            "The number of training epochs",
            "The size of each parameter update step",
            "The batch size during training",
            "The number of layers in the network",
        ],
        "answer": 1,
        "explanation": "The learning rate (lr) scales the gradient before subtracting it from the parameters. A large lr causes large steps (risk of divergence); a small lr causes small steps (slow convergence).",
    },
    {
        "id": 21,
        "category": "optimization",
        "difficulty": "beginner",
        "question": "Backpropagation uses which calculus rule to compute gradients through layers?",
        "options": [
            "Product rule",
            "Quotient rule",
            "Chain rule",
            "L'Hopital's rule",
        ],
        "answer": 2,
        "explanation": "Backpropagation applies the chain rule of calculus: dL/dW = dL/da * da/dW, propagating gradients backward through each layer of the network.",
    },
    {
        "id": 22,
        "category": "optimization",
        "difficulty": "intermediate",
        "question": "What is the main advantage of mini-batch gradient descent over full-batch gradient descent?",
        "options": [
            "It always finds the global minimum",
            "It introduces noise that can help escape local minima and is more memory efficient",
            "It requires no learning rate tuning",
            "It is guaranteed to converge faster",
        ],
        "answer": 1,
        "explanation": "Mini-batch gradient descent uses a subset of data per update, which is more memory efficient and introduces stochastic noise. This noise can help escape sharp local minima.",
    },
    {
        "id": 23,
        "category": "optimization",
        "difficulty": "intermediate",
        "question": "Which of the following best describes what batch normalization does?",
        "options": [
            "It clips gradients to prevent explosion",
            "It normalizes the outputs of a layer to have zero mean and unit variance within each mini-batch",
            "It randomly sets activations to zero during training",
            "It rescales the learning rate based on gradient history",
        ],
        "answer": 1,
        "explanation": "Batch normalization normalizes layer activations over the current mini-batch, then applies learned scale and shift parameters. This stabilizes training and can allow higher learning rates.",
    },
    {
        "id": 24,
        "category": "optimization",
        "difficulty": "advanced",
        "question": "Adam optimizer combines momentum with which other technique?",
        "options": [
            "Learning rate decay",
            "Gradient clipping",
            "Adaptive per-parameter learning rates (like RMSProp)",
            "Second-order curvature information",
        ],
        "answer": 2,
        "explanation": "Adam maintains both a first moment estimate (like momentum) and a second moment estimate of the gradients (like RMSProp). It adapts the learning rate for each parameter individually.",
    },
    # decompositions - beginner
    {
        "id": 25,
        "category": "decompositions",
        "difficulty": "beginner",
        "question": "What does SVD stand for?",
        "options": [
            "Standard Variance Decomposition",
            "Singular Value Decomposition",
            "Stochastic Variational Dynamics",
            "Symmetric Vector Diagonalization",
        ],
        "answer": 1,
        "explanation": "SVD stands for Singular Value Decomposition. It factorizes any matrix A into A = U S V^T, where U and V are orthogonal and S is diagonal with non-negative singular values.",
    },
    {
        "id": 26,
        "category": "decompositions",
        "difficulty": "beginner",
        "question": "PCA finds the directions of maximum variance using which mathematical objects?",
        "options": [
            "Singular values of the data matrix",
            "Eigenvectors of the covariance matrix",
            "Rows of the QR decomposition",
            "Diagonal entries of the Cholesky factor",
        ],
        "answer": 1,
        "explanation": "PCA computes the covariance matrix of the data and then finds its eigenvectors. The eigenvector with the largest eigenvalue points in the direction of greatest variance.",
    },
    {
        "id": 27,
        "category": "decompositions",
        "difficulty": "intermediate",
        "question": "The Cholesky decomposition A = L L^T only exists when A is:",
        "options": [
            "Square and diagonal",
            "Rectangular with full rank",
            "Symmetric and positive definite",
            "Orthogonal",
        ],
        "answer": 2,
        "explanation": "Cholesky decomposition requires the matrix to be symmetric (A = A^T) and positive definite (all eigenvalues > 0). It produces a unique lower triangular factor L.",
    },
    {
        "id": 28,
        "category": "decompositions",
        "difficulty": "intermediate",
        "question": "In QR decomposition A = QR, what property does Q satisfy?",
        "options": [
            "Q is diagonal",
            "Q is upper triangular",
            "Q is orthogonal: Q^T Q = I",
            "Q is the inverse of A",
        ],
        "answer": 2,
        "explanation": "In QR decomposition, Q is an orthogonal matrix satisfying Q^T Q = I (and Q Q^T = I if Q is square). R is upper triangular.",
    },
    {
        "id": 29,
        "category": "decompositions",
        "difficulty": "advanced",
        "question": "The best rank-k approximation to a matrix A (minimizing Frobenius norm error) is given by which theorem?",
        "options": [
            "Cayley-Hamilton theorem",
            "Eckart-Young theorem (using top-k SVD components)",
            "Spectral theorem for symmetric matrices",
            "Perron-Frobenius theorem",
        ],
        "answer": 1,
        "explanation": "The Eckart-Young theorem states that the best rank-k approximation in Frobenius (or spectral) norm is obtained by keeping only the top-k singular values and vectors from the SVD.",
    },
    {
        "id": 30,
        "category": "decompositions",
        "difficulty": "advanced",
        "question": "Which decomposition is most numerically stable for solving linear least squares problems?",
        "options": [
            "LU decomposition",
            "Cholesky decomposition of normal equations",
            "QR decomposition",
            "Eigendecomposition",
        ],
        "answer": 2,
        "explanation": "QR decomposition is preferred for least squares because it avoids squaring the condition number of A (as happens with the normal equations A^T A x = A^T b), making it more numerically stable.",
    },
    # statistics - beginner
    {
        "id": 31,
        "category": "statistics",
        "difficulty": "beginner",
        "question": "What does standardization transform data to have?",
        "options": [
            "Values between 0 and 1",
            "Zero mean and unit variance",
            "All positive values",
            "Integer values only",
        ],
        "answer": 1,
        "explanation": "Standardization (z-score normalization) subtracts the mean and divides by the standard deviation, resulting in a distribution with mean=0 and variance=1.",
    },
    {
        "id": 32,
        "category": "statistics",
        "difficulty": "beginner",
        "question": "Pearson correlation r = 0 implies:",
        "options": [
            "The variables are independent",
            "There is no linear relationship between the variables",
            "The covariance is positive",
            "The variables are identical",
        ],
        "answer": 1,
        "explanation": "r = 0 means there is no linear relationship. The variables may still have a nonlinear relationship. Independence implies r = 0 but not vice versa.",
    },
    {
        "id": 33,
        "category": "statistics",
        "difficulty": "beginner",
        "question": "Covariance(X, X) equals:",
        "options": [
            "0",
            "1",
            "The variance of X",
            "The standard deviation of X",
        ],
        "answer": 2,
        "explanation": "Cov(X, X) = E[(X - mu)^2] which is exactly the definition of Var(X). Variance is a special case of covariance where both variables are the same.",
    },
    {
        "id": 34,
        "category": "statistics",
        "difficulty": "intermediate",
        "question": "Which preprocessing step should you apply before PCA?",
        "options": [
            "Rounding all values to integers",
            "Log-transforming the targets",
            "Standardizing features to zero mean and unit variance",
            "Applying one-hot encoding to categorical features",
        ],
        "answer": 2,
        "explanation": "PCA is sensitive to feature scale. Features with larger variance will dominate the principal components. Standardizing ensures each feature contributes equally to the analysis.",
    },
    {
        "id": 35,
        "category": "statistics",
        "difficulty": "intermediate",
        "question": "The covariance matrix is always:",
        "options": [
            "Diagonal",
            "Invertible",
            "Symmetric and positive semi-definite",
            "Orthogonal",
        ],
        "answer": 2,
        "explanation": "The covariance matrix is symmetric because Cov(X_i, X_j) = Cov(X_j, X_i), and positive semi-definite because variance along any direction is non-negative.",
    },
    {
        "id": 36,
        "category": "statistics",
        "difficulty": "advanced",
        "question": "In the context of bias-variance tradeoff, a high-variance model is one that:",
        "options": [
            "Underfits the training data",
            "Has high training error and high test error",
            "Fits training data well but generalizes poorly to new data",
            "Has low training error and low test error",
        ],
        "answer": 2,
        "explanation": "A high-variance model overfits: it memorizes training data (low training error) but fails to generalize (high test error). Reducing model complexity or using regularization reduces variance.",
    },
    {
        "id": 37,
        "category": "statistics",
        "difficulty": "advanced",
        "question": "Min-max normalization is sensitive to outliers because:",
        "options": [
            "It uses the mean which outliers inflate",
            "It uses the min and max, which outliers directly affect",
            "It changes the distribution to non-Gaussian",
            "It requires computing eigenvalues",
        ],
        "answer": 1,
        "explanation": "Min-max normalization maps x to (x - min) / (max - min). A single extreme outlier can drastically change the min or max, compressing all other values into a tiny range.",
    },
]


def get_questions(category=None, difficulty=None):
    """Return questions filtered by optional category and difficulty."""
    results = list(_QUESTIONS)
    if category is not None:
        results = [q for q in results if q["category"] == category]
    if difficulty is not None:
        results = [q for q in results if q["difficulty"] == difficulty]
    return results


def get_random_quiz(n=10, category=None, difficulty=None):
    """Return n randomly selected questions, optionally filtered by category and difficulty."""
    pool = get_questions(category=category, difficulty=difficulty)
    if n >= len(pool):
        return random.sample(pool, len(pool))
    return random.sample(pool, n)


def check_answer(question_id, answer_index):
    """Check whether answer_index is correct for the question with the given id.

    Returns a dict with keys: correct (bool), explanation (str), correct_answer (int).
    Raises KeyError if question_id is not found.
    """
    question = None
    for q in _QUESTIONS:
        if q["id"] == question_id:
            question = q
            break
    if question is None:
        raise KeyError("Question not found: {}".format(question_id))
    correct = answer_index == question["answer"]
    return {
        "correct": correct,
        "explanation": question["explanation"],
        "correct_answer": question["answer"],
    }
