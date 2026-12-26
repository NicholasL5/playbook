"""X always includes the column of ones. y holds 0s and 1s."""
import numpy as np


def sigmoid(z):
    """1 / (1 + e^-z), element by element."""
    return 1 / (1 + np.exp(-z))


def log_loss(X, y, theta):
    """Average log loss. Clip probabilities to [1e-12, 1 - 1e-12] so log(0) never happens."""
    h = np.clip(sigmoid(X @ theta), 1e-12, 1 - 1e-12)
    return -(y * np.log(h) + (1 - y) * np.log(1 - h)).mean()


def gradient(X, y, theta):
    """Gradient of the log loss. Returns (n,)."""
    return X.T @ (sigmoid(X @ theta) - y) / len(y)


def fit_gradient_descent(X, y, learning_rate, steps):
    """Start from zeros and return theta."""
    theta = np.zeros(X.shape[1])
    for _ in range(steps):
        theta = theta - learning_rate * gradient(X, y, theta)
    return theta


def fit_newton(X, y, steps=10):
    """Start from zeros and return theta."""
    theta = np.zeros(X.shape[1])
    for _ in range(steps):
        h = sigmoid(X @ theta)
        hessian = (X.T * (h * (1 - h))) @ X / len(y)
        theta = theta - np.linalg.solve(hessian, gradient(X, y, theta))
    return theta


def classify(X, theta, threshold=0.5):
    """1 where the probability is at least `threshold`, otherwise 0."""
    return (sigmoid(X @ theta) >= threshold).astype(int)


def precision_recall_f1(y, prediction):
    """Returns (precision, recall, f1). Use 0.0 where a denominator is zero."""
    hits = int(((prediction == 1) & (y == 1)).sum())
    flagged = int((prediction == 1).sum())
    actual = int((y == 1).sum())
    precision = hits / flagged if flagged else 0.0
    recall = hits / actual if actual else 0.0
    total = precision + recall
    return precision, recall, 2 * precision * recall / total if total else 0.0
