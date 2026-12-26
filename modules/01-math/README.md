# 01 · Math you actually need

**Goal:** understand three ideas that every later module uses: the dot product, the
gradient, and conditional probability.

## 1. Linear algebra: the dot product

Multiply matching entries and add them up:

$$a \cdot b = \sum_i a_i b_i$$

`[2, 3] · [4, 1] = 2*4 + 3*1 = 11`. There are two ways to read it:

- **As a weighted sum.** If `a` holds feature values and `b` holds their weights, the dot product is a score.
- **As agreement.** It is positive when two vectors point the same way, zero when they
  are perpendicular, and negative when they point apart.

The length of a vector is $\lVert a \rVert = \sqrt{a \cdot a}$.

**Projection** is the shadow one vector casts on another:

$$\text{proj}_b(a) = \frac{a \cdot b}{b \cdot b}\, b$$

What is left over, $a - \text{proj}_b(a)$, is perpendicular to $b$. Linear regression
(module 03) and PCA (module 12) are both projections.

## 2. Calculus: the gradient

A derivative is a slope: how much the output changes when you nudge the input.
You can estimate it by doing exactly that:

$$f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$$

For $f(x) = x^2$ at $x = 3$ with $h = 0.01$: $(9.0601 - 8.9401) / 0.02 = 6$, which matches $2x$.

With several inputs, take one slope per input while holding the others still. The list of
slopes is the **gradient**, $\nabla f$. It points in the direction of steepest increase.

To make $f$ smaller, step the other way. That is **gradient descent**:

$$x \leftarrow x - \alpha \nabla f(x)$$

$\alpha$ is the learning rate. If it is too small, progress is slow. If it is too large, you
overshoot and can diverge. Most of modern ML training is a variation of this line.

## 3. Probability: updating a belief

$P(A \mid B)$ is the probability of $A$ given that $B$ happened. Bayes' rule turns one
conditional around:

$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

**Example.** 1% of parcels are damaged. A scanner flags 90% of damaged parcels, and also
flags 5% of good ones. A parcel is flagged. How likely is it to be damaged?

Picture 10,000 parcels:

- 100 are damaged, and 90 of those are flagged.
- 9,900 are good, and 495 of those are flagged.
- So 585 are flagged and 90 of them are damaged: $90 / 585 \approx 15\%$.

Most people guess close to 90%. The good parcels win because there are so many of them.
This matters again in module 04 when one class is rare.

**Maximum likelihood** is the other idea to keep: choose the parameters that make the data
you saw most probable. After 7 heads in 10 flips, the maximum likelihood estimate of
$P(\text{heads})$ is 0.7. For data from a Gaussian it gives the sample mean, and the variance
divided by $m$ (not $m - 1$).

## Exercises

Fill in `exercise.py`, then run `python check.py 01`.

## Check yourself

1. The gradient at your current point is `[4, -2]`. Which way does gradient descent move each coordinate?
2. In the scanner example, damage rises to 50% of parcels. What is the answer now?

<details><summary>Answers</summary>

1. The first goes down and the second goes up: always against the gradient.
2. $0.9 \times 0.5 / (0.9 \times 0.5 + 0.05 \times 0.5) \approx 95\%$. The scanner is the same, but the starting odds changed.
</details>

Next: [02 · Data workflow](../02-data-workflow/README.md)
