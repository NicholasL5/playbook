"""X always includes the column of ones, except where noted."""
import numpy as np


def predict(X, theta):
    """Predictions for every row. X: (m, n), theta: (n,). Returns (m,)."""
    raise NotImplementedError


def cost(X, y, theta):
    """J(theta) = sum of squared errors / (2m)."""
    raise NotImplementedError


def gradient(X, y, theta):
    """Gradient of the cost. Returns (n,)."""
    raise NotImplementedError


def gradient_descent(X, y, learning_rate, steps):
    """Start from zeros. Returns (theta, history), where history has the cost after each step."""
    raise NotImplementedError


def normal_equation(X, y):
    """Solve X^T X theta = X^T y."""
    raise NotImplementedError


def locally_weighted_predict(x_train, y_train, x_query, tau):
    """Predict y at one number x_query. x_train: (m,), without the ones column."""
    raise NotImplementedError
