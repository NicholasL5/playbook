"""X always includes the column of ones, except where noted."""
import numpy as np


def predict(X, theta):
    """Predictions for every row. X: (m, n), theta: (n,). Returns (m,)."""
    return X @ theta


def cost(X, y, theta):
    """J(theta) = sum of squared errors / (2m)."""
    error = predict(X, theta) - y
    return (error @ error) / (2 * len(y))


def gradient(X, y, theta):
    """Gradient of the cost. Returns (n,)."""
    return X.T @ (predict(X, theta) - y) / len(y)


def gradient_descent(X, y, learning_rate, steps):
    """Start from zeros. Returns (theta, history), where history has the cost after each step."""
    theta = np.zeros(X.shape[1])
    history = []
    for _ in range(steps):
        theta = theta - learning_rate * gradient(X, y, theta)
        history.append(cost(X, y, theta))
    return theta, history


def normal_equation(X, y):
    """Solve X^T X theta = X^T y."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def locally_weighted_predict(x_train, y_train, x_query, tau):
    """Predict y at one number x_query. x_train: (m,), without the ones column."""
    X = np.column_stack([np.ones(len(x_train)), x_train])
    weights = np.exp(-((x_train - x_query) ** 2) / (2 * tau**2))
    XtW = X.T * weights
    theta = np.linalg.solve(XtW @ X, XtW @ y_train)
    return theta[0] + theta[1] * x_query
