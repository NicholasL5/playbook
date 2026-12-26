import numpy as np
import pandas as pd


def check_clean(w):
    df = pd.DataFrame({
        "distance_km": [2.0, 2.0, -5.0, 4.0, 6.0, 8.0],
        "parcels": [1.0, 1.0, 50.0, np.nan, 3.0, 9.0],
        "minutes": [10.0, 10.0, 12.0, 20.0, 25.0, 33.0],
    })
    before = df.copy()
    got = w.clean(df)
    pd.testing.assert_frame_equal(df, before)
    assert list(got["distance_km"]) == [2, 4, 6, 8], "expected the duplicate and negative rows gone"
    assert list(got["parcels"]) == [1, 3, 3, 9], "fill with the median of the remaining rows"


def check_train_test_split(w):
    X = np.arange(40).reshape(20, 2)
    y = X[:, 0] * 10
    a = w.train_test_split(X, y, 0.25, seed=1)
    assert [len(part) for part in a] == [15, 5, 15, 5], "wrong sizes"
    np.testing.assert_array_equal(a[0][:, 0] * 10, a[2], err_msg="X_train and y_train no longer match")
    np.testing.assert_array_equal(a[1][:, 0] * 10, a[3], err_msg="X_test and y_test no longer match")
    assert sorted(np.concatenate([a[2], a[3]])) == sorted(y), "each row must appear exactly once"
    assert list(np.concatenate([a[2], a[3]])) != list(y), "shuffle first"
    b = w.train_test_split(X, y, 0.25, seed=1)
    np.testing.assert_array_equal(a[1], b[1], err_msg="the same seed must give the same split")


def check_scaler(w):
    train = np.array([[0.0, 10.0], [2.0, 30.0]])
    mean, std = w.fit_scaler(train)
    np.testing.assert_allclose(w.scale(train, mean, std), [[-1, -1], [1, 1]])
    np.testing.assert_allclose(w.scale(np.array([[4.0, 20.0]]), mean, std), [[3, 0]])


def check_errors(w):
    y, p = np.array([0.0, 0.0]), np.array([1.0, -7.0])
    np.testing.assert_allclose(w.mae(y, p), 4)
    np.testing.assert_allclose(w.rmse(y, p), 5)


def check_baseline_mae(w):
    got = w.baseline_mae(np.array([10.0, 20.0]), np.array([15.0, 25.0]))
    np.testing.assert_allclose(got, 5, err_msg="use the training mean, not the test mean")
