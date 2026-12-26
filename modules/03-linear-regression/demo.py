"""Predict delivery minutes from distance. Saves plots/linear_regression.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import solution as lr

rng = np.random.default_rng(1)
km = rng.uniform(0.5, 15, 120)
minutes = 8 + 14 * np.sqrt(km) + rng.normal(scale=3, size=120)

z = (km - km.mean()) / km.std()
X = np.column_stack([np.ones(len(z)), z])
theta, history = lr.gradient_descent(X, minutes, learning_rate=0.1, steps=200)
print("gradient descent:", theta.round(3))
print("normal equation: ", lr.normal_equation(X, minutes).round(3))

grid = np.linspace(km.min(), km.max(), 100)
line = theta[0] + theta[1] * (grid - km.mean()) / km.std()
curve = [lr.locally_weighted_predict(km, minutes, q, tau=1.5) for q in grid]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.scatter(km, minutes, s=14, color="0.65", label="deliveries")
left.plot(grid, line, color="#1f5fa8", lw=2, label="straight line")
left.plot(grid, curve, color="#c2571a", lw=2, label="locally weighted")
left.set(xlabel="distance (km)", ylabel="minutes", title="The fit")
left.legend(frameon=False)
right.plot(range(1, len(history) + 1), history, color="#1f5fa8", lw=2)
right.set(xlabel="step", ylabel="cost", title="Gradient descent learning")
for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

out = Path(__file__).parent / "plots"
out.mkdir(exist_ok=True)
fig.savefig(out / "linear_regression.png", dpi=130)
print("saved", out / "linear_regression.png")
