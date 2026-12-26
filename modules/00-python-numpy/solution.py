import numpy as np


def column_means(X):
    """Mean of each column. X: (m, n). Returns (n,)."""
    return X.mean(axis=0)


def rows_above(X, column, threshold):
    """Rows of X whose value in `column` is greater than `threshold`."""
    return X[X[:, column] > threshold]


def add_intercept(X):
    """Put a column of ones in front of X. Returns (m, n + 1)."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


def min_max_scale(X):
    """Rescale each column so its minimum is 0 and its maximum is 1."""
    low = X.min(axis=0)
    return (X - low) / (X.max(axis=0) - low)


def distances_to(X, point):
    """Straight-line distance from every row of X to `point`. Returns (m,)."""
    return np.sqrt(((X - point) ** 2).sum(axis=1))
