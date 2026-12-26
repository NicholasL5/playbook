# 00 · Python and NumPy

**Goal:** be comfortable enough with arrays to write ML code without loops.

New to Python? First learn variables, lists, `if`, `for` and functions from the
[official tutorial](https://docs.python.org/3/tutorial/), chapters 3 to 5. Then come back.

## Why arrays

A dataset is a table. Suppose you record three deliveries:

| distance (km) | parcels |
|---|---|
| 2 | 1 |
| 5 | 3 |
| 9 | 2 |

In NumPy that is one array:

```python
import numpy as np
X = np.array([[2, 1], [5, 3], [9, 2]])
X.shape   # (3, 2): 3 rows, 2 columns
```

This playbook always uses the same convention: **rows are examples, columns are
features**. We write `m` for the number of examples and `n` for the number of features.

## Four things to know

**1. Indexing**

```python
X[0]             # first row: [2, 1]
X[:, 0]          # first column: [2, 5, 9]
X[X[:, 0] > 4]   # rows where distance is above 4
```

**2. Axis.** `axis=0` collapses the rows and leaves one result per column.
`axis=1` collapses the columns and leaves one result per row.

```python
X.mean(axis=0)   # [5.33, 2.0], the mean of each column
X.sum(axis=1)    # [3, 8, 11], the sum of each row
```

**3. Broadcasting.** NumPy stretches the smaller array to fit the larger one.
Subtracting an array of shape `(2,)` from one of shape `(3, 2)` subtracts it from every row:

```python
X - X.mean(axis=0)   # every column now has mean 0
```

**4. Matrix multiplication.** `@` multiplies matrices, while `*` multiplies element by element.

```python
X @ np.array([10, 1])   # [21, 53, 92], that is 10*distance + 1*parcels per row
```

That last line is already a prediction from a linear model. Module 03 is about
choosing the `[10, 1]` well.

## Common mistakes

- `(3,)` and `(3, 1)` are different shapes. Subtracting one from the other gives a
  `(3, 3)` array and no error. When a result looks odd, print `.shape` first.
- A slice such as `X[:, 0]` is a view. Changing it changes `X`. Use `.copy()` if you need your own.

## Exercises

Fill in `exercise.py`, then run `python check.py 00`. Don't use any `for` loops.

## Check yourself

1. `X` has shape `(100, 5)`. What is the shape of `X.mean(axis=0)`? Of `X[:, 0]`?
2. Why does `X - X.mean(axis=1)` fail for that `X`?

<details><summary>Answers</summary>

1. `(5,)` and `(100,)`.
2. `X.mean(axis=1)` has shape `(100,)`. Broadcasting lines up the last dimensions, and
   100 doesn't match 5. `X.mean(axis=1, keepdims=True)` has shape `(100, 1)` and works.
</details>

Next: [01 · Math you actually need](../01-math/README.md)
