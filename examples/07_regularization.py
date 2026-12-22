import numpy as np
from sklearn.linear_model import Ridge

x = np.array([-1.0, 0.0, 1.0])
y = np.array([1.0, 3.0, 5.0])  # exactly y = 3 + 2x
X = np.column_stack([np.ones(3), x])
m = len(y)
L = np.diag([0.0, 1.0])  # the zero leaves the intercept alone


def cost(theta, lam):
    residual = X @ theta - y
    return (residual @ residual + lam * theta @ L @ theta) / (2 * m)


print("lambda  intercept  slope  squared residuals")
for lam in (0.0, 2.0, 8.0, 100.0):
    theta = np.linalg.solve(X.T @ X + lam * L, X.T @ y)
    residual = X @ theta - y
    print(f"{lam:6.0f}  {theta[0]:9.3f}  {theta[1]:5.3f}  {residual @ residual:17.3f}")

    np.testing.assert_allclose(theta, [3.0, 4.0 / (2.0 + lam)])  # the formula by hand
    gradient = (X.T @ residual + lam * L @ theta) / m
    np.testing.assert_allclose(gradient, 0.0, atol=1e-12)
    library = Ridge(alpha=lam).fit(x[:, None], y)  # same objective, times 2m
    np.testing.assert_allclose(library.predict(x[:, None]), X @ theta)

# With lambda = 2 the flatter line wins, although it misses two of the three points.
exact, ridge = np.array([3.0, 2.0]), np.array([3.0, 1.0])
print(f"J(slope 2) = {cost(exact, 2.0):.3f}, J(slope 1) = {cost(ridge, 2.0):.3f}")
np.testing.assert_allclose([cost(exact, 2.0), cost(ridge, 2.0)], [4 / 3, 2 / 3])
