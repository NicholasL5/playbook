import numpy as np


def check_project(w):
    a, b = np.array([3.0, 4.0]), np.array([2.0, 0.0])
    np.testing.assert_allclose(w.project(a, b), [3, 0])
    a, b = np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, -1.0])
    assert abs((a - w.project(a, b)) @ b) < 1e-9, "what is left over should be perpendicular to b"


def check_numerical_gradient(w):
    x = np.array([3.0, -1.0])
    got = w.numerical_gradient(lambda v: v[0] ** 2 + 5 * v[0] * v[1], x)
    np.testing.assert_allclose(got, [1, 15], atol=1e-5)
    np.testing.assert_array_equal(x, [3, -1], err_msg="x was modified")


def check_minimize(w):
    target = np.array([4.0, -2.0])
    got = w.minimize(lambda v: 2 * (v - target), np.zeros(2), 0.1, 200)
    np.testing.assert_allclose(got, target, atol=1e-6)
    one = w.minimize(lambda v: 2 * v, np.array([1.0]), 0.1, 1)
    np.testing.assert_allclose(one, [0.8])


def check_bayes(w):
    np.testing.assert_allclose(w.bayes(0.01, 0.9, 0.05), 90 / 585)
    np.testing.assert_allclose(w.bayes(0.5, 0.9, 0.05), 0.45 / 0.475)


def check_gaussian_mle(w):
    np.testing.assert_allclose(w.gaussian_mle(np.array([1.0, 2.0, 3.0, 6.0])), (3, 3.5))
