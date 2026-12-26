import numpy as np

X = np.array([[2.0, 1.0], [5.0, 3.0], [9.0, 2.0]])


def check_column_means(w):
    np.testing.assert_allclose(w.column_means(X), [16 / 3, 2])


def check_rows_above(w):
    np.testing.assert_array_equal(w.rows_above(X, 0, 4), X[1:])
    assert w.rows_above(X, 1, 99).shape == (0, 2), "should return no rows"


def check_add_intercept(w):
    np.testing.assert_array_equal(w.add_intercept(X), [[1, 2, 1], [1, 5, 3], [1, 9, 2]])


def check_min_max_scale(w):
    np.testing.assert_allclose(w.min_max_scale(X), [[0, 0], [3 / 7, 1], [1, 0.5]])


def check_distances_to(w):
    np.testing.assert_allclose(w.distances_to(np.array([[3.0, 4.0], [0, 0]]), np.zeros(2)), [5, 0])
