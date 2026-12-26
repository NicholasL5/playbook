import numpy as np


def project(a, b):
    """The projection (shadow) of vector a onto vector b."""
    return (a @ b) / (b @ b) * b


def numerical_gradient(f, x, h=1e-5):
    """Estimate the gradient of f at x by nudging one coordinate at a time.

    f takes an array of shape (n,) and returns a number. Don't modify x.
    """
    gradient = np.zeros(len(x))
    for i in range(len(x)):
        step = np.zeros(len(x))
        step[i] = h
        gradient[i] = (f(x + step) - f(x - step)) / (2 * h)
    return gradient


def minimize(gradient, x0, learning_rate, steps):
    """Run gradient descent from x0. `gradient` is a function of x."""
    x = x0
    for _ in range(steps):
        x = x - learning_rate * gradient(x)
    return x


def bayes(prior, true_positive_rate, false_positive_rate):
    """P(condition | positive test)."""
    hit = true_positive_rate * prior
    false_alarm = false_positive_rate * (1 - prior)
    return hit / (hit + false_alarm)


def gaussian_mle(x):
    """Maximum likelihood (mean, variance) of a 1D Gaussian."""
    mean = x.mean()
    return mean, ((x - mean) ** 2).mean()
