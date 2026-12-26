import numpy as np

rng = np.random.default_rng(0)
X = np.column_stack([np.ones(200), rng.normal(size=(200, 2))])
TRUE = np.array([4.0, 3.0, -2.0])
y = X @ TRUE + rng.normal(scale=0.1, size=200)


def check_predict(w):
    np.testing.assert_allclose(w.predict(np.array([[1.0, 2.0], [1.0, 5.0]]), np.array([1.0, 10.0])), [21, 51])


def check_cost(w):
    small = np.array([[1.0], [2.0]])
    np.testing.assert_allclose(w.cost(small, np.array([2.0, 4.0]), np.zeros(1)), 5)


def check_gradient(w):
    small = np.array([[1.0], [2.0]])
    np.testing.assert_allclose(w.gradient(small, np.array([2.0, 4.0]), np.zeros(1)), [-5])


def check_gradient_descent(w):
    small = np.array([[1.0], [2.0]])
    theta, _ = w.gradient_descent(small, np.array([2.0, 4.0]), 0.1, 1)
    np.testing.assert_allclose(theta, [0.5])
    theta, history = w.gradient_descent(X, y, 0.1, 500)
    np.testing.assert_allclose(theta, TRUE, atol=0.05)
    assert len(history) == 500, "record the cost after every step"
    assert history[-1] < history[0], "the cost should fall"


def check_normal_equation(w):
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    np.testing.assert_allclose(w.normal_equation(X, y), best, atol=1e-8)


def check_locally_weighted_predict(w):
    x = np.linspace(0, 6, 200)
    got = w.locally_weighted_predict(x, np.sin(x), np.pi / 2, tau=0.2)
    np.testing.assert_allclose(got, 1, atol=0.03)
    np.testing.assert_allclose(w.locally_weighted_predict(x, 2 * x + 1, 3.0, tau=0.5), 7)
