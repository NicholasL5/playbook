"""Predict late deliveries. Saves plots/logistic_regression.png."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import solution as lr

rng = np.random.default_rng(2)
km = rng.uniform(1, 15, 400)
traffic = rng.uniform(0, 10, 400)
late = (rng.random(400) < lr.sigmoid(-9 + 0.5 * km + 0.7 * traffic)).astype(int)

X = np.column_stack([np.ones(400), km, traffic])
train, test = slice(0, 300), slice(300, 400)
theta = lr.fit_newton(X[train], late[train])

print("always 'on time' accuracy:", (late[test] == 0).mean().round(3))
print("model accuracy:           ", (lr.classify(X[test], theta) == late[test]).mean().round(3))
for threshold in (0.3, 0.5, 0.7):
    p, r, f = lr.precision_recall_f1(late[test], lr.classify(X[test], theta, threshold))
    print(f"threshold {threshold}: precision {p:.2f}  recall {r:.2f}  F1 {f:.2f}")

fig, axis = plt.subplots(figsize=(6, 4.5))
for value, marker, color, name in ((0, "o", "#1f5fa8", "on time"), (1, "x", "#c2571a", "late")):
    axis.scatter(km[late == value], traffic[late == value], s=22, marker=marker, color=color, label=name)
grid = np.linspace(1, 15, 2)
axis.plot(grid, -(theta[0] + theta[1] * grid) / theta[2], color="0.2", lw=2, label="50% boundary")
axis.set(xlabel="distance (km)", ylabel="traffic (0-10)", ylim=(-0.3, 10.3), title="Which deliveries run late?")
axis.spines[["top", "right"]].set_visible(False)
axis.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()

out = Path(__file__).parent / "plots"
out.mkdir(exist_ok=True)
fig.savefig(out / "logistic_regression.png", dpi=130)
print("saved", out / "logistic_regression.png")
