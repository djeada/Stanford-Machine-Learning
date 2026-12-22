"""One-vs-all logistic regression and a ready-made neural network for exercise 3.

All models expect examples whose first entry is the constant 1.
"""

from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class ModelBase(ABC):
    """A classifier that learns from examples and then answers with a label."""

    @abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Learn from the examples in the rows of ``x`` and their labels ``y``."""

    @abstractmethod
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the label for one example, or for each row of a matrix."""


class MulticlassLogisticRegression(ModelBase):
    """One regularized logistic regression per class, each against all the others."""

    def __init__(self, _lambda: float = 0, max_iterations: int = 50):
        self._lambda = _lambda
        self.max_iterations = max_iterations
        self.labels = None  # the label that belongs to each row of thetas
        self.thetas = None  # one row of parameters per class
        self.cost_history = []  # one list of costs per class

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        y = np.ravel(y)
        self.labels = np.unique(y)
        self.thetas = np.zeros((len(self.labels), x.shape[1]))
        self.cost_history = [[] for _ in self.labels]
        for i, label in enumerate(self.labels):
            self.optimize_theta(x, (y == label).astype(float), i)

    def hypothesis_function(self, x: np.ndarray) -> np.ndarray:
        """The answers of all classifiers: one row per example, one column per class."""
        return expit(np.asarray(x) @ self.thetas.T)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The label whose classifier is the most confident."""
        return self.labels[np.argmax(self.hypothesis_function(x), axis=-1)]

    def compute_cost(self, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        """Average log loss of one classifier (``y`` holds 0 and 1) plus the penalty."""
        z = x @ theta
        penalty = self._lambda / (2 * len(y)) * np.sum(theta[1:] ** 2)
        return float(np.mean(np.logaddexp(0, z) - y * z)) + penalty

    def compute_gradient(
        self, theta: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """The partial derivatives of ``compute_cost`` with respect to ``theta``."""
        gradient = x.T @ (expit(x @ theta) - y) / len(y)
        gradient[1:] += self._lambda / len(y) * theta[1:]  # theta_0 goes free
        return gradient

    def optimize_theta(self, x: np.ndarray, y: np.ndarray, theta_index: int) -> None:
        """Fit the classifier in row ``theta_index`` with conjugate gradients."""
        history = self.cost_history[theta_index]
        history.append(self.compute_cost(self.thetas[theta_index], x, y))
        self.thetas[theta_index] = minimize(
            self.compute_cost,
            self.thetas[theta_index],
            args=(x, y),
            jac=self.compute_gradient,
            method="CG",
            callback=lambda theta: history.append(self.compute_cost(theta, x, y)),
            options={"maxiter": self.max_iterations},
        ).x


class NeuralNetwork(ModelBase):
    """A network with one hidden layer.

    The output units follow the order of the supplied weights: they stand for the
    digits 1, 2, ..., 9, 0. In this exercise the weights are given; ``fit`` learns
    them by stochastic gradient descent, and exercise 4 does it properly.
    """

    def __init__(
        self, input_layer_size: int, hidden_layer_size: int, output_layer_size: int
    ):
        self.output_layer_size = output_layer_size
        rng = np.random.default_rng(0)
        # Small random weights of both signs keep the sigmoids in their steep middle part.
        self.theta_1 = rng.uniform(
            -0.12, 0.12, (hidden_layer_size, input_layer_size + 1)
        )
        self.theta_2 = rng.uniform(
            -0.12, 0.12, (output_layer_size, hidden_layer_size + 1)
        )

    def propagate_forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return a2 (with its constant 1 in front) and a3 for one example or a matrix."""
        hidden = expit(np.asarray(x) @ self.theta_1.T)
        hidden = np.concatenate([np.ones((*hidden.shape[:-1], 1)), hidden], axis=-1)
        return hidden, expit(hidden @ self.theta_2.T)

    def propagate_backward(
        self, row: np.ndarray, y: np.ndarray, hidden: np.ndarray, output: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gradients of the log loss of one example; ``y`` has a single 1 at the right unit."""
        delta_3 = output - y
        a_2 = hidden[1:]
        delta_2 = (delta_3 @ self.theta_2[:, 1:]) * a_2 * (1 - a_2)
        return np.outer(delta_2, row), np.outer(delta_3, hidden)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.1,
        iterations: int = 10,
        regularization: float = 0.0,
    ) -> None:
        """Go through the examples ``iterations`` times and take a small step after each one.

        The order is shuffled every time. The file is sorted by digit, and 500 equal
        digits in a row would make the network forget all the others.
        """
        targets = np.eye(self.output_layer_size)[
            (np.ravel(y) - 1) % self.output_layer_size
        ]
        rng = np.random.default_rng(0)
        for _ in range(iterations):
            for i in rng.permutation(len(x)):
                row, target = x[i], targets[i]
                grad_1, grad_2 = self.propagate_backward(
                    row, target, *self.propagate_forward(row)
                )
                grad_1[:, 1:] += regularization * self.theta_1[:, 1:]
                grad_2[:, 1:] += regularization * self.theta_2[:, 1:]
                self.theta_1 = self.theta_1 - learning_rate * grad_1
                self.theta_2 = self.theta_2 - learning_rate * grad_2

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The digit of the output unit with the largest value."""
        return (
            np.argmax(self.propagate_forward(x)[1], axis=-1) + 1
        ) % self.output_layer_size
