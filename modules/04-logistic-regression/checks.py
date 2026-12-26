import numpy as np

rng = np.random.default_rng(0)
X = np.column_stack([np.ones(400), rng.normal(size=(400, 2))])
y = (rng.random(400) < 1 / (1 + np.exp(-(X @ np.array([-0.5, 2.0, -1.0]))))).astype(int)


def check_sigmoid(w):
    np.testing.assert_allclose(w.sigmoid(np.array([0.0, np.log(3), -np.log(3)])), [0.5, 0.75, 0.25])


def check_log_loss(w):
    np.testing.assert_allclose(w.log_loss(X, y, np.zeros(3)), np.log(2))
    sure = w.log_loss(np.array([[1.0]]), np.array([0]), np.array([100.0]))
    assert np.isfinite(sure), "clip the probabilities before taking the log"
    assert sure > 20, "confident and wrong should cost a lot"


def check_gradient(w):
    theta, h = np.array([0.3, -0.2, 0.5]), 1e-5
    p = lambda t: 1 / (1 + np.exp(-(X @ t)))
    loss = lambda t: -(y * np.log(p(t)) + (1 - y) * np.log(1 - p(t))).mean()
    expected = [(loss(theta + h * e) - loss(theta - h * e)) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(w.gradient(X, y, theta), expected, atol=1e-7)


def slope_at(theta):
    return X.T @ (1 / (1 + np.exp(-(X @ theta))) - y) / len(y)


def check_fit_gradient_descent(w):
    np.testing.assert_allclose(w.fit_gradient_descent(X, y, 0.5, 1), -0.5 * slope_at(np.zeros(3)))
    theta = w.fit_gradient_descent(X, y, 0.5, 3000)
    np.testing.assert_allclose(slope_at(theta), 0, atol=1e-5, err_msg="not at the minimum yet")


def check_fit_newton(w):
    theta = w.fit_newton(X, y, steps=10)
    np.testing.assert_allclose(slope_at(theta), 0, atol=1e-9, err_msg="not at the minimum yet")


def check_classify(w):
    rows = np.array([[1.0, -2.0], [1.0, 0.0], [1.0, 2.0]])
    theta = np.array([0.0, 1.0])
    np.testing.assert_array_equal(w.classify(rows, theta), [0, 1, 1])
    np.testing.assert_array_equal(w.classify(rows, theta, threshold=0.7), [0, 0, 1])


def check_precision_recall_f1(w):
    truth = np.array([1] * 16 + [0] * 4)
    guess = np.array([1] * 8 + [0] * 8 + [1] * 2 + [0] * 2)
    np.testing.assert_allclose(w.precision_recall_f1(truth, guess), (0.8, 0.5, 0.8 / 1.3))
    np.testing.assert_allclose(w.precision_recall_f1(truth, np.zeros(20, int)), (0, 0, 0))
