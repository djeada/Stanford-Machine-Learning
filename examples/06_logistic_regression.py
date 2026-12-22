import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # the sigmoid 1 / (1 + exp(-z)), safe for large |z|
from sklearn.linear_model import LogisticRegression

# Four students: hours of study compared with the average, and whether they passed.
hours = np.array([-2.0, -1.0, 1.0, 2.0])
y = np.array([0.0, 1.0, 0.0, 1.0])
X = np.column_stack([np.ones(4), hours])


def cost(theta):
    z = X @ theta
    return np.mean(np.logaddexp(0.0, z) - y * z)  # log(1 + e^z) - y z


def gradient(theta):
    return X.T @ (expit(X @ theta) - y) / len(y)


theta = np.zeros(2)
np.testing.assert_allclose(cost(theta), np.log(2))
np.testing.assert_allclose(gradient(theta), [0.0, -0.25])
print(f"at theta = (0, 0): J = {cost(theta):.4f}, gradient = {gradient(theta)}")

theta = theta - 1.0 * gradient(theta)
print(f"after one step, alpha = 1: theta = {theta}, J = {cost(theta):.4f}")

best = minimize(cost, theta, jac=gradient, method="BFGS", options={"gtol": 1e-9})
print(f"minimum: slope = {best.x[1]:.4f}, J = {best.fun:.4f}")
for h, p in zip(hours, expit(X @ best.x)):
    print(f"  {h:+.0f} h: probability of passing {p:.3f}")

# scikit-learn penalizes large slopes by default. A huge C switches that off.
library = LogisticRegression(C=1e8, tol=1e-10).fit(hours[:, None], y)
np.testing.assert_allclose(library.coef_[0, 0], best.x[1], atol=1e-4)
np.testing.assert_allclose(library.intercept_[0], best.x[0], atol=1e-4)
