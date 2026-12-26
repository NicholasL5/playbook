# 04 · Logistic regression

**Goal:** predict a yes/no answer with a probability, and judge the result honestly.
Matches CS229 lecture 3.

## The idea

Will this delivery be late (1) or on time (0)? A straight line can output 3.7 or −2, which
makes no sense as a probability. So take the same weighted sum and squash it into 0–1 with
the **sigmoid**:

$$h_\theta(x) = g(\theta^T x), \qquad g(z) = \frac{1}{1 + e^{-z}}$$

| $z$ | −5 | −1 | 0 | 1 | 5 |
|---|---|---|---|---|---|
| $g(z)$ | 0.007 | 0.27 | 0.5 | 0.73 | 0.993 |

Predict "late" when the probability is at least 0.5, which is the same as $\theta^T x \ge 0$. So
the boundary between the classes is still a straight line.

## The cost: log loss

$$J(\theta) = -\frac{1}{m} \sum_i \left[ y^{(i)} \log h^{(i)} + (1 - y^{(i)}) \log (1 - h^{(i)}) \right]$$

Only one half is active for each example. If the truth is 1:

- You said 0.9: the cost is 0.11.
- You said 0.5: the cost is 0.69.
- You said 0.01: the cost is 4.61. Being confident and wrong is expensive.

This is maximum likelihood again, with a coin flip in place of the Gaussian.

## The gradient

$$\nabla J(\theta) = \frac{1}{m} X^T (g(X\theta) - y)$$

It has the same form as linear regression: error times feature. That is no accident. Both
are **generalized linear models**: pick a distribution for $y$ from the exponential family
(Gaussian, Bernoulli, Poisson and others), and this same update appears.

## Newton's method

Gradient descent knows the slope. Newton's method also uses the curvature, so it can jump
close to the bottom of the bowl:

$$\theta \leftarrow \theta - H^{-1} \nabla J(\theta), \qquad H = \frac{1}{m} X^T S X$$

$S$ is diagonal with entries $h^{(i)}(1 - h^{(i)})$. It often converges in under ten steps, but
each step solves an $n \times n$ system.

**Watch out:** if a line separates the classes perfectly, the weights grow forever, because
larger weights keep making the model more confident. Regularisation (module 07) fixes this.

## The perceptron

Replace the sigmoid with a hard step (1 if $z \ge 0$, otherwise 0) and keep the same update, one
example at a time. That is the perceptron. It gives no probabilities, but
it is an ancestor of the neural networks in module 09.

## Is the model any good?

If 2% of deliveries are late, always saying "on time" is 98% accurate and useless. Use:

- **Precision:** of the deliveries you called late, how many were?
- **Recall:** of the deliveries that were late, how many did you catch?
- **F1:** $2PR / (P + R)$, which is high only when both are.

Raising the threshold above 0.5 usually improves precision, and it can only lower recall or
leave it the same. Which matters more depends on the cost of each mistake, so it is a decision
about your problem, not about the math.

## Exercises

Fill in `exercise.py`, run `python check.py 04`, then see it work with
`python modules/04-logistic-regression/demo.py`.

## Check yourself

1. $\theta^T x = 0$. What probability does the model give?
2. You flag 10 deliveries as late. 8 really are, and 8 other late ones slipped past. Precision and recall?
3. For a cancer screening test, would you favour precision or recall?

<details><summary>Answers</summary>

1. 0.5.
2. Precision 8/10 = 0.8. Recall 8/16 = 0.5.
3. Usually recall. A missed case tends to cost more than a follow-up test, though too many false alarms cause harm too.
</details>

Next: 05 · Generative models (planned). See the [roadmap](../../README.md#roadmap).
