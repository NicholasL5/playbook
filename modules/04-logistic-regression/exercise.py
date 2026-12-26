"""X always includes the column of ones. y holds 0s and 1s."""
import numpy as np


def sigmoid(z):
    """1 / (1 + e^-z), element by element."""
    raise NotImplementedError


def log_loss(X, y, theta):
    """Average log loss. Clip probabilities to [1e-12, 1 - 1e-12] so log(0) never happens."""
    raise NotImplementedError


def gradient(X, y, theta):
    """Gradient of the log loss. Returns (n,)."""
    raise NotImplementedError


def fit_gradient_descent(X, y, learning_rate, steps):
    """Start from zeros and return theta."""
    raise NotImplementedError


def fit_newton(X, y, steps=10):
    """Start from zeros and return theta."""
    raise NotImplementedError


def classify(X, theta, threshold=0.5):
    """1 where the probability is at least `threshold`, otherwise 0."""
    raise NotImplementedError


def precision_recall_f1(y, prediction):
    """Returns (precision, recall, f1). Use 0.0 where a denominator is zero."""
    raise NotImplementedError
