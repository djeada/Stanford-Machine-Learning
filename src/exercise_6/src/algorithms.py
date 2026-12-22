"""Support vector machines for exercise 6, on top of scikit-learn's SVC.

The labels are 0 and 1. The penalty ``c`` and the width ``sigma`` are the C and
sigma of the course.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from sklearn.svm import SVC


def gaussian_kernel(a: np.ndarray, b: np.ndarray, sigma: float) -> np.ndarray:
    """The matrix of similarities exp(-|a_i - b_j|^2 / (2 sigma^2)) of all pairs of rows."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    distance2 = np.sum((a[:, np.newaxis] - b) ** 2, axis=2)
    return np.exp(-distance2 / (2 * sigma**2))


class SvmClassifier(ABC):
    """What the linear and the Gaussian SVM share."""

    def __init__(self, c: float = 1.0):
        self.c = c
        self.model = None

    @abstractmethod
    def _create(self) -> SVC:
        """The untrained scikit-learn model."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model = self._create().fit(x, np.ravel(y))

    def score(self, x: np.ndarray) -> np.ndarray:
        """theta^T x, or its kernel version. The prediction is 1 where it is positive."""
        return self.model.decision_function(np.atleast_2d(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(np.atleast_2d(x))

    def error(self, x: np.ndarray, y: np.ndarray) -> float:
        """The fraction of wrong predictions."""
        return float(np.mean(self.predict(x) != np.ravel(y)))


class LinearSvm(SvmClassifier):
    """SVM with a straight boundary (a hyperplane in more than two dimensions)."""

    def _create(self) -> SVC:
        return SVC(C=self.c, kernel="linear")

    @property
    def theta(self) -> np.ndarray:
        """(theta_0, theta_1, ..., theta_n)"""
        return np.r_[self.model.intercept_, self.model.coef_[0]]

    @property
    def street_width(self) -> float:
        """Distance between the lines with the scores -1 and 1."""
        return float(2 / np.linalg.norm(self.theta[1:]))


class GaussianSvm(SvmClassifier):
    """SVM with a Gaussian kernel, which can draw curved boundaries."""

    def __init__(self, c: float = 1.0, sigma: float = 0.1):
        super().__init__(c)
        self.sigma = sigma

    def _create(self) -> SVC:
        # scikit-learn writes the kernel as exp(-gamma |a - b|^2)
        return SVC(C=self.c, kernel="rbf", gamma=1 / (2 * self.sigma**2))


def search_c_and_sigma(
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    possible_c: Sequence[float],
    possible_sigma: Sequence[float],
) -> tuple[GaussianSvm, np.ndarray]:
    """Train every pair on (x, y) and judge it on (x_val, y_val).

    Returns the best model and the table of validation errors, one row for each C
    and one column for each sigma. The first of several equally good pairs wins.
    """
    errors = np.empty((len(possible_c), len(possible_sigma)))
    best = None
    for row, c in enumerate(possible_c):
        for column, sigma in enumerate(possible_sigma):
            model = GaussianSvm(c, sigma)
            model.fit(x, y)
            errors[row, column] = model.error(x_val, y_val)
            if best is None or errors[row, column] < best[0]:
                best = errors[row, column], model
    return best[1], errors
