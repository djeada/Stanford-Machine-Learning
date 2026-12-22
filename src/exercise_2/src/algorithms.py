"""Logistic regression for exercise 2, without and with a penalty on the parameters.

Both models expect a design matrix ``x`` whose first column holds ones, and
labels ``y`` that are 0 or 1.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class LogisticRegression:
    """Logistic regression, fitted by minimizing the average log loss."""

    def __init__(self):
        self.theta = None
        self.cost_history = []

    def hypothesis_function(self, x: np.ndarray) -> np.ndarray:
        """h(x) = g(x theta), the probability of y = 1. ``expit`` is the sigmoid g."""
        return expit(np.asarray(x) @ self.theta)

    def cost(self, x: np.ndarray, y: np.ndarray) -> float:
        """J(theta) = average of -y log h - (1 - y) log(1 - h).

        With h = g(z) this equals log(1 + e^z) - y z. In that form a very large
        score does not lead to log(0).
        """
        z = x @ self.theta
        return float(np.mean(np.logaddexp(0, z) - y * z))

    def gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The partial derivatives of J: X^T (h - y) / m."""
        return x.T @ (self.hypothesis_function(x) - y) / len(y)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Minimize the cost with BFGS, which uses the gradient, starting from theta = 0."""

        def cost_and_gradient(theta):
            self.theta = theta
            return self.cost(x, y), self.gradient(x, y)

        def record(theta):
            self.cost_history.append(cost_and_gradient(theta)[0])

        start = np.zeros(x.shape[1])
        self.cost_history = [cost_and_gradient(start)[0]]
        self.theta = minimize(
            cost_and_gradient,
            start,
            jac=True,
            method="BFGS",
            callback=record,
            options={"maxiter": 5000, "gtol": 1e-6},
        ).x

    def predict(self, x: np.ndarray) -> np.ndarray:
        """1 where the probability is at least one half, otherwise 0."""
        return (self.hypothesis_function(x) >= 0.5).astype(int)

    def boundary(self, x1: np.ndarray) -> np.ndarray:
        """The x2 on the line theta_0 + theta_1 x1 + theta_2 x2 = 0 (two features only)."""
        return -(self.theta[0] + self.theta[1] * x1) / self.theta[2]


class RegularizedLogisticRegression(LogisticRegression):
    """Logistic regression with the penalty lambda/(2m) * sum of theta_j^2, j >= 1."""

    def __init__(self, _lambda: float = 0):
        super().__init__()
        self._lambda = _lambda

    def cost(self, x: np.ndarray, y: np.ndarray) -> float:
        penalty = self._lambda / (2 * len(y)) * np.sum(self.theta[1:] ** 2)
        return super().cost(x, y) + penalty

    def gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gradient = super().gradient(x, y)
        gradient[1:] += self._lambda / len(y) * self.theta[1:]  # theta_0 goes free
        return gradient
