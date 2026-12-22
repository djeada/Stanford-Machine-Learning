"""Regularized linear and polynomial regression, and the two diagnostic curves, for exercise 5.

All models take a matrix ``x`` with a column of ones in front and a flat vector ``y``.
"""

from collections.abc import Sequence
from copy import deepcopy

import numpy as np


class LinearRegression:
    """Linear regression with the penalty lambda/(2m) * sum of theta_j^2 for j >= 1."""

    def __init__(self, _lambda: float = 0.0):
        self._lambda = _lambda
        self.theta = None

    def design(self, x: np.ndarray) -> np.ndarray:
        """The matrix that is multiplied by theta. Here it is ``x`` itself."""
        return np.atleast_2d(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.design(x) @ self.theta

    def error(self, x: np.ndarray, y: np.ndarray) -> float:
        """Mean squared error / 2, without the penalty. Use it to judge a model."""
        errors = self.predict(x) - y
        return errors @ errors / (2 * len(y))

    def compute_cost(self, x: np.ndarray, y: np.ndarray) -> float:
        """The error plus the penalty. This is what training minimizes."""
        return (
            self.error(x, y)
            + self._lambda / (2 * len(y)) * self.theta[1:] @ self.theta[1:]
        )

    def compute_cost_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The derivatives of the cost, one for each entry of theta."""
        penalty = self._lambda * np.asarray(self.theta, dtype=float)
        penalty[0] = 0  # theta_0 only shifts the curve up or down, so it is free
        return (self.design(x).T @ (self.predict(x) - y) + penalty) / len(y)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Find the minimum of the cost exactly.

        The penalty lambda * theta_j^2 is the squared error of an extra example with
        the target 0 and the single feature sqrt(lambda) in column j. With these rows
        added, this is an ordinary least-squares problem.
        """
        a = self.design(x)
        extra = np.sqrt(self._lambda) * np.eye(a.shape[1])[1:]
        targets = np.concatenate([y, np.zeros(len(extra))])
        self.theta = np.linalg.lstsq(np.vstack([a, extra]), targets, rcond=None)[0]

    def coefficients(self) -> np.ndarray:
        """The factors of 1, x, x^2, ... in the hypothesis."""
        return self.theta

    def __str__(self) -> str:
        first, *rest = self.coefficients()
        text = f"y = {first:.3g}"
        for power, value in enumerate(rest, 1):
            text += f" {'-' if value < 0 else '+'} {abs(value):.3g}x"
            text += f"^{power}" if power > 1 else ""
        return text


class FeatureNormalizer:
    """Subtract the mean and divide by the standard deviation, column by column.

    Mean and deviation come from the training data given to the constructor. New
    examples must be scaled with these same numbers.
    """

    def __init__(self, x: np.ndarray, excluded_columns: tuple[int, ...] = ()):
        """``excluded_columns`` stay as they are, e.g. ``(0,)`` for the column of ones."""
        x = np.asarray(x, dtype=float)
        self.means = x.mean(axis=0)
        self.stds = x.std(axis=0)

        # A constant column (or a single example) has no spread to divide by.
        constant = np.ptp(x, axis=0) == 0
        self.means[constant] = x[0, constant]
        self.stds[constant] = 1

        for i in excluded_columns:
            self.means[i] = 0
            self.stds[i] = 1

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x) - self.means) / self.stds

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x) * self.stds + self.means


class PolynomialRegression(LinearRegression):
    """Linear regression on the scaled powers x, x^2, ..., x^p of a single feature."""

    def __init__(self, p: int, _lambda: float = 0.0):
        super().__init__(_lambda)
        self.p = p
        self.feature_normalizer = None

    def powers(self, x: np.ndarray) -> np.ndarray:
        return np.atleast_2d(x)[:, 1:2] ** np.arange(1, self.p + 1)

    def design(self, x: np.ndarray) -> np.ndarray:
        """Powers, scaled as in training, with a column of ones in front."""
        scaled = self.feature_normalizer.normalize(self.powers(x))
        return np.column_stack([np.ones(len(scaled)), scaled])

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.feature_normalizer = FeatureNormalizer(self.powers(x))
        super().fit(x, y)

    def coefficients(self) -> np.ndarray:
        """theta belongs to the scaled powers, so undo the scaling."""
        slopes = self.theta[1:] / self.feature_normalizer.stds
        return np.r_[self.theta[0] - slopes @ self.feature_normalizer.means, slopes]


def learning_curve(
    model: LinearRegression,
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Train on the first i examples for i = 1, ..., m; return training and validation errors.

    The training error is measured on the i examples used, the validation error on
    all of ``x_val``. ``model`` itself is not changed.
    """
    model = deepcopy(model)
    errors = []
    for i in range(1, len(y) + 1):
        model.fit(x[:i], y[:i])
        errors.append((model.error(x[:i], y[:i]), model.error(x_val, y_val)))
    return tuple(np.array(errors).T)


def validation_curve(
    p: int,
    lambdas: Sequence[float],
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Training and validation error of a polynomial of degree ``p`` for every lambda."""
    errors = []
    for _lambda in lambdas:
        model = PolynomialRegression(p, _lambda)
        model.fit(x, y)
        errors.append((model.error(x, y), model.error(x_val, y_val)))
    return tuple(np.array(errors).T)
