import numpy as np
from scipy.special import expit

# Three points and the model h(x) = theta * x: one pass through the data, two ways.
x, y, alpha = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 7.0]), 0.1
batch = 0 - alpha * np.mean((0 * x - y) * x)
theta, path = 0.0, []
for xi, yi in zip(x, y):  # do not wait for the others, step at once
    theta -= alpha * (theta * xi - yi) * xi
    path.append(round(float(theta), 3))
best = (x @ y) / (x @ x)
print(f"batch step: {batch:.3f}   three single steps: {path}   best: {best:.3f}")
np.testing.assert_allclose(path, [0.2, 0.72, 2.172])
assert abs(theta - best) < abs(batch - best)

# Map-reduce: two workers with 2 and 4 examples send sums, and the master divides.
X = np.column_stack([np.ones(6), np.linspace(-1, 1, 6)])
y = X @ [1, 2]
parts = [slice(0, 2), slice(2, 6)]
sums = [X[p].T @ (X[p] @ np.zeros(2) - y[p]) for p in parts]  # map
gradient = sum(sums) / 6  # reduce
wrong = np.mean([s / n for s, n in zip(sums, (2, 4))], axis=0)
print("gradient from the workers:", gradient.round(4))
print("mean of the workers' means:", wrong.round(4), "(not the same)")
np.testing.assert_allclose(gradient, X.T @ (0 - y) / 6)
assert not np.allclose(wrong, gradient)

# A stream of a million examples. Only 1000 of them are in memory at any time.
truth, theta = np.array([-1.0, 2.0, 0.5]), np.zeros(3)
rng = np.random.default_rng(0)
for t in range(1000):
    X = np.column_stack([np.ones(1000), rng.normal(size=(1000, 2))])
    y = rng.random(1000) < expit(X @ truth)  # clicked or not
    theta -= 20 / (t + 20) * X.T @ (expit(X @ theta) - y) / 1000
print("learned from the stream:", theta.round(2), "  truth:", truth)
np.testing.assert_allclose(theta, truth, atol=0.05)
