# 03 · Linear regression

**Goal:** build your first learning algorithm, train it two ways, and see why both agree.
Matches CS229 lectures 2 and 3.

## The idea

Predict delivery minutes from distance by drawing the best straight line through past
deliveries. With several features, the prediction is a weighted sum:

$$h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_n x_n = \theta^T x$$

$\theta_0$ is the intercept: the minutes a delivery takes even at zero distance. To fit it into
the dot product, we add a column of ones to `X`. In code, all predictions at once are `X @ theta`.

## What does "best" mean?

Measure the misses, square them, and add them up:

$$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right)^2$$

$x^{(i)}$ is the $i$-th example. The $\frac12$ only makes the derivative tidier.
(CS229 leaves out the $\frac1m$. The best $\theta$ is the same, but with the average the
learning rate doesn't depend on the dataset size.)

**Why squared?** Assume each answer is the line plus Gaussian noise. Then the $\theta$ that
makes your data most probable is exactly the one that minimises squared error. This is the
maximum likelihood idea from module 01.

## Way 1: gradient descent

The gradient of $J$ is

$$\nabla J(\theta) = \frac{1}{m} X^T (X\theta - y)$$

In words: each weight's slope is the average of (error × that feature). Then repeat
$\theta \leftarrow \theta - \alpha \nabla J(\theta)$.

One step by hand, with two examples $(x=1, y=2)$ and $(x=2, y=4)$, no intercept, starting at
$\theta = 0$ with $\alpha = 0.1$:

- Errors: $0 - 2 = -2$ and $0 - 4 = -4$
- Gradient: $(-2 \cdot 1 + -4 \cdot 2) / 2 = -5$
- Update: $\theta = 0 - 0.1 \cdot (-5) = 0.5$, moving toward the true answer, 2

**Three versions.** *Batch* uses all examples per step. *Stochastic* uses one, so it is noisy
but cheap. *Mini-batch* uses a few dozen and is the usual choice for neural networks.

**Scale your features first** (module 02). If one feature runs 0–1 and another 0–10,000, no
single learning rate suits both.

## Way 2: the normal equation

$J$ is a bowl, so its lowest point is where the gradient is zero. Solving for it gives

$$X^T X \theta = X^T y$$

This is one step with no learning rate. The cost is solving an $n \times n$ system, which gets slow
with many thousands of features. Use `np.linalg.solve(A, b)` and not `np.linalg.inv`: it is
faster and more accurate.

| | Gradient descent | Normal equation |
|---|---|---|
| Learning rate | Must be chosen | None |
| Many features | Fine | Slow |
| Works for other models | Yes | Only linear regression |

## Bending the line: locally weighted regression

What if the data curves? For each query point, fit a fresh line that cares mostly about
nearby examples. Each example gets the weight

$$w^{(i)} = \exp\left(-\frac{(x^{(i)} - x)^2}{2\tau^2}\right)$$

and you solve $X^T W X \theta = X^T W y$. The bandwidth $\tau$ sets what counts as nearby. Too
small and the curve chases noise. Too large and you are back to one straight line.

This method is **non-parametric**: it must keep the whole training set to make a prediction.

## Exercises

Fill in `exercise.py`, run `python check.py 03`, then see it work with
`python modules/03-linear-regression/demo.py`.

## Check yourself

1. Your cost goes 10, 14, 31, 90. What do you change?
2. When does $X^T X$ have no inverse?
3. Can linear regression fit $y = \theta_0 + \theta_1 x + \theta_2 x^2$?

<details><summary>Answers</summary>

1. Lower the learning rate. It is overshooting.
2. When features repeat each other, such as distance in km and in miles, or when there are fewer examples than features.
3. Yes. Add $x^2$ as a column. "Linear" refers to the weights, not the features.
</details>

Next: [04 · Logistic regression](../04-logistic-regression/README.md)
