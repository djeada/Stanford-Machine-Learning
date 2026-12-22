"""Linear regression for exercise 1, by gradient descent and by the normal equation.

Both models expect a design matrix ``x`` whose first column holds ones, so that
the hypothesis is the single product ``x @ theta``.
"""

from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np


class LinearRegressionBase(ABC):
    """What the two models share: the hypothesis, its cost and its gradient."""

    def __init__(self):
        self.theta = None

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Set ``theta`` from the m x (n+1) matrix ``x`` and the m targets ``y``."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return h(x) for one example or for a matrix with one example per row."""
        return np.asarray(x) @ self.theta

    def cost(self, x: np.ndarray, y: np.ndarray) -> float:
        """J(theta) = 1/(2m) * sum of the squared errors."""
        errors = self.predict(x) - y
        return errors @ errors / (2 * len(y))

    def gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The n+1 partial derivatives of J: X^T (X theta - y) / m."""
        return x.T @ (self.predict(x) - y) / len(y)

    def copy(self) -> "LinearRegressionBase":
        return deepcopy(self)

    def __str__(self) -> str:
        names = (
            ["x"]
            if len(self.theta) == 2
            else [f"x{j}" for j in range(1, len(self.theta))]
        )
        terms = [
            f" {'-' if t < 0 else '+'} {abs(t):.2f}{n}"
            for t, n in zip(self.theta[1:], names)
        ]
        return f"y = {self.theta[0]:.2f}" + "".join(terms)


class LinearRegressionGD(LinearRegressionBase):
    """Linear regression by batch gradient descent, starting from theta = 0.

    ``theta_history`` and ``cost_history`` begin with the starting point, so
    after k steps they have k + 1 entries.
    """

    def __init__(self, alpha: float = 0.01, num_iters: int = 1500):
        super().__init__()
        self.alpha = alpha
        self.num_iters = num_iters
        self.theta_history = []
        self.cost_history = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.theta = np.zeros(x.shape[1])
        self.theta_history = [self.theta]
        self.cost_history = [self.cost(x, y)]
        for _ in range(self.num_iters):
            # A new array each time: an in-place "-=" would also overwrite the history.
            self.theta = self.theta - self.alpha * self.gradient(x, y)
            self.theta_history.append(self.theta)
            self.cost_history.append(self.cost(x, y))


class LinearRegressionNE(LinearRegressionBase):
    """Linear regression by the normal equation X^T X theta = X^T y."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        # lstsq instead of an inverse: if columns of x repeat each other, X^T X has
        # no inverse, and lstsq returns the shortest of the many best parameters.
        self.theta = np.linalg.lstsq(x.T @ x, x.T @ y, rcond=None)[0]
