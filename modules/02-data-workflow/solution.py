import numpy as np


def clean(df):
    """Clean a table with columns distance_km, parcels and minutes.

    In this order: drop duplicate rows, keep rows with distance_km > 0, and fill
    missing parcels with the median of the remaining rows. Don't modify df.
    """
    df = df.drop_duplicates()
    df = df[df["distance_km"] > 0].copy()
    df["parcels"] = df["parcels"].fillna(df["parcels"].median())
    return df


def train_test_split(X, y, test_fraction, seed):
    """Shuffle, then split. Returns X_train, X_test, y_train, y_test.

    The test set has round(m * test_fraction) rows. The same seed must give the same split.
    """
    order = np.random.default_rng(seed).permutation(len(X))
    test_size = round(len(X) * test_fraction)
    test, train = order[:test_size], order[test_size:]
    return X[train], X[test], y[train], y[test]


def fit_scaler(X):
    """Mean and standard deviation of each column."""
    return X.mean(axis=0), X.std(axis=0)


def scale(X, mean, std):
    """Standardise X using numbers from fit_scaler."""
    return (X - mean) / std


def mae(y, prediction):
    """Mean absolute error."""
    return np.abs(y - prediction).mean()


def rmse(y, prediction):
    """Root mean squared error."""
    return np.sqrt(((y - prediction) ** 2).mean())


def baseline_mae(y_train, y_test):
    """MAE on the test set when you always predict the training mean."""
    return mae(y_test, y_train.mean())
