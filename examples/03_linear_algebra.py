import numpy as np

# One product prices four houses with three competing rules at once.
houses = np.column_stack([np.ones(4), [2104, 1416, 1534, 852]])
rules = np.array([[-40, 200, -150], [0.25, 0.1, 0.4]])
print("one column per rule ($1000):\n", houses @ rules)
np.testing.assert_allclose((houses @ rules)[1], [314, 341.6, 416.4])

# Three houses, two parameters: the best fit leaves a perpendicular residual.
X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
y = np.array([1.0, 2.0, 2.0])
theta = np.linalg.solve(X.T @ X, X.T @ y)
residual = y - X @ theta
print("theta:", theta.round(4), " residual:", residual.round(4))
np.testing.assert_allclose(theta, [2 / 3, 1 / 2])
np.testing.assert_allclose(X.T @ residual, 0, atol=1e-12)

# List the size twice. Now many parameter vectors give the same predictions.
twice = np.column_stack([X, X[:, 1]])
shortest, _, rank, _ = np.linalg.lstsq(twice, y, rcond=None)
other = shortest + np.array([0, 10, -10])
print(
    "rank:", rank, " shortest solution:", shortest.round(4), " another:", other.round(4)
)
assert rank == 2 < twice.shape[1]
np.testing.assert_allclose(shortest, [2 / 3, 1 / 4, 1 / 4])
np.testing.assert_allclose(twice @ shortest, twice @ other)

# A trap: a column minus a flat array is a table of all pairs, not three residuals.
column = (X @ theta).reshape(-1, 1)
print("shape of column - flat array:", (column - y).shape)
assert (column - y).shape == (3, 3)
