# 02 · Data workflow

**Goal:** go from a messy table to a fair test of a model. Get this wrong and the
results of every algorithm in this playbook will mislead you.

## The steps

1. **Ask a question a prediction can answer.** "How many minutes will this delivery take?"
2. **Look at the data.** Use `df.head()`, `df.info()`, `df.describe()`, and plot it.
3. **Clean it.** Handle duplicates, impossible values and missing values.
4. **Split it** into training, validation and test sets.
5. **Set a baseline.** What does the simplest possible guess score?
6. **Fit, measure, improve.**

## Types of problem

| You have | You want | Name | Modules |
|---|---|---|---|
| Inputs and known answers | A number | Regression | 03 |
| Inputs and known answers | A category | Classification | 04–09 |
| Inputs only | Groups or structure | Unsupervised learning | 11–12 |
| Actions and rewards | A strategy | Reinforcement learning | 13–14 |

## Cleaning

```python
df = df.drop_duplicates()
df = df[df["distance_km"] > 0]    # a negative distance is a recording error
df["parcels"] = df["parcels"].fillna(df["parcels"].median())
```

Ask why a value is missing before you fill it. If drivers skip the form on their
busiest days, the gap itself carries information.

In real work, compute that median from the training rows only, for the reason below.

## Splitting

A model can memorise the answers it was shown, so you test it on data it has never seen.

- **Training set** (about 60–80%): fit the model.
- **Validation set** (10–20%): choose between models and settings.
- **Test set** (10–20%): look once, at the end.

Shuffle before splitting, unless the data is ordered in time. Then train on the past and
test on the future, because that is how the model will be used.

## Data leakage

Leakage means information from the test set, or from the future, slips into training.
The score looks great and then the model fails in real use.

The classic case is scaling. **Standardising** gives each feature mean 0 and standard
deviation 1:

$$x' = \frac{x - \mu}{\sigma}$$

Compute $\mu$ and $\sigma$ from the training set, then apply those same numbers to
the test set:

```python
mean, std = fit_scaler(X_train)
X_train = scale(X_train, mean, std)
X_test = scale(X_test, mean, std)     # not fit_scaler(X_test)
```

## Baselines and error

**Mean absolute error** (MAE) is the average size of a miss, in the original units. **Root
mean squared error** (RMSE) punishes large misses more.

An MAE of 6 minutes means nothing alone. If always guessing the average gives an MAE of
6.2, your model has learned almost nothing. Always compute the baseline first.

## Exercises

Fill in `exercise.py`, then run `python check.py 02`.

## Check yourself

1. You try 50 models on the test set and report the best score. What went wrong?
2. Predicting whether a delivery is late, you include a column called `refund_issued`. Is that safe?

<details><summary>Answers</summary>

1. You used the test set to choose, so the best score is partly luck. Choose on the validation set.
2. No. Refunds happen after a late delivery, so the value isn't known at prediction time. That is leakage.
</details>

Next: [03 · Linear regression](../03-linear-regression/README.md)
