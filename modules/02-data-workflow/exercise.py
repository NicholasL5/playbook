import numpy as np


def clean(df):
    """Clean a table with columns distance_km, parcels and minutes.

    In this order: drop duplicate rows, keep rows with distance_km > 0, and fill
    missing parcels with the median of the remaining rows. Don't modify df.
    """
    raise NotImplementedError


def train_test_split(X, y, test_fraction, seed):
    """Shuffle, then split. Returns X_train, X_test, y_train, y_test.

    The test set has round(m * test_fraction) rows. The same seed must give the same split.
    """
    raise NotImplementedError


def fit_scaler(X):
    """Mean and standard deviation of each column."""
    raise NotImplementedError


def scale(X, mean, std):
    """Standardise X using numbers from fit_scaler."""
    raise NotImplementedError


def mae(y, prediction):
    """Mean absolute error."""
    raise NotImplementedError


def rmse(y, prediction):
    """Root mean squared error."""
    raise NotImplementedError


def baseline_mae(y_train, y_test):
    """MAE on the test set when you always predict the training mean."""
    raise NotImplementedError
