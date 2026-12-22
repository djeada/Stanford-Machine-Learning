import numpy as np
from sklearn.linear_model import LinearRegression

size = np.array([1.0, 2.0, 3.0])  # 1000 square feet
price = np.array([1.0, 2.0, 2.0])  # $100 000


def cost(t0, t1):
    return np.mean((t0 + t1 * size - price) ** 2) / 2


def gradient(t0, t1):
    error = t0 + t1 * size - price
    return np.mean(error), np.mean(error * size)


alpha = 0.1
t0 = t1 = 0.0
print("step  theta0  theta1  cost")
for step in range(2001):
    if step in (0, 1, 2, 10, 100, 1000, 2000):
        print(f"{step:4d}  {t0:.4f}  {t1:.4f}  {cost(t0, t1):.6f}")
    slope0, slope1 = gradient(t0, t1)  # both slopes before either update
    t0, t1 = t0 - alpha * slope0, t1 - alpha * slope1

# The same answer without a single step: slope = covariance / variance.
dx, dy = size - size.mean(), price - price.mean()
exact1 = (dx @ dy) / (dx @ dx)
exact0 = price.mean() - exact1 * size.mean()
library = LinearRegression().fit(size[:, None], price)
print(
    f"exact: theta0 = {exact0:.4f}, theta1 = {exact1:.4f}, cost = {cost(exact0, exact1):.6f}"
)

np.testing.assert_allclose(gradient(0.0, 0.0), [-5 / 3, -11 / 3])
np.testing.assert_allclose([exact0, exact1], [2 / 3, 1 / 2])
np.testing.assert_allclose([t0, t1], [exact0, exact1], atol=1e-8)
np.testing.assert_allclose([library.intercept_, library.coef_[0]], [exact0, exact1])
np.testing.assert_allclose(cost(exact0, exact1), 1 / 36)
