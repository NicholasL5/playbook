import numpy as np


def project(a, b):
    """The projection (shadow) of vector a onto vector b."""
    raise NotImplementedError


def numerical_gradient(f, x, h=1e-5):
    """Estimate the gradient of f at x by nudging one coordinate at a time.

    f takes an array of shape (n,) and returns a number. Don't modify x.
    """
    raise NotImplementedError


def minimize(gradient, x0, learning_rate, steps):
    """Run gradient descent from x0. `gradient` is a function of x."""
    raise NotImplementedError


def bayes(prior, true_positive_rate, false_positive_rate):
    """P(condition | positive test)."""
    raise NotImplementedError


def gaussian_mle(x):
    """Maximum likelihood (mean, variance) of a 1D Gaussian."""
    raise NotImplementedError
