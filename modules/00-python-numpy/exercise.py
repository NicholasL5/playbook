import numpy as np


def column_means(X):
    """Mean of each column. X: (m, n). Returns (n,)."""
    raise NotImplementedError


def rows_above(X, column, threshold):
    """Rows of X whose value in `column` is greater than `threshold`."""
    raise NotImplementedError


def add_intercept(X):
    """Put a column of ones in front of X. Returns (m, n + 1)."""
    raise NotImplementedError


def min_max_scale(X):
    """Rescale each column so its minimum is 0 and its maximum is 1."""
    raise NotImplementedError


def distances_to(X, point):
    """Straight-line distance from every row of X to `point`. Returns (m,)."""
    raise NotImplementedError
