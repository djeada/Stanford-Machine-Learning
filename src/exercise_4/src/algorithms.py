"""A neural network with one hidden layer that learns by backpropagation (exercise 4).

Examples have the constant 1 as their first entry. Labels are the integers
0, ..., K-1, and output unit k stands for the label k.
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


class NeuralNetwork(ModelBase):
    """Input layer, one hidden layer and one output unit per class, all with sigmoids."""

    def __init__(
        self,
        input_layer_size: int,
        hidden_layer_size: int,
        output_layer_size: int,
        _lambda: float = 0.0,
        max_iterations: int = 100,
        seed: int = 0,
    ):
        self.output_layer_size = output_layer_size
        self._lambda = _lambda
        self.max_iterations = max_iterations
        self.cost_history = []

        rng = np.random.default_rng(seed)
        self.theta_1 = self.initial_weights(rng, hidden_layer_size, input_layer_size)
        self.theta_2 = self.initial_weights(rng, output_layer_size, hidden_layer_size)

    @staticmethod
    def initial_weights(
        rng: np.random.Generator, units: int, inputs: int
    ) -> np.ndarray:
        """Random weights between -e and e, with e = sqrt(6 / (inputs + units)).

        They must differ, or all hidden units would stay copies of each other, and
        they must be small, or the sigmoids would start where they are flat.
        """
        limit = np.sqrt(6 / (inputs + units))
        return rng.uniform(-limit, limit, (units, inputs + 1))

    def sigmoid(self, z: np.ndarray) -> np.ndarray:
        return expit(z)

    def sigmoid_gradient(self, z: np.ndarray) -> np.ndarray:
        """g'(z) = g(z)(1 - g(z)). The argument is the score z, not the activation g(z)."""
        return self.sigmoid(z) * (1 - self.sigmoid(z))

    def scores(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return z2, a2 (with its constant 1 in front) and z3 for one example or a matrix."""
        z_2 = np.asarray(x) @ self.theta_1.T
        a_2 = np.concatenate(
            [np.ones((*z_2.shape[:-1], 1)), self.sigmoid(z_2)], axis=-1
        )
        return z_2, a_2, a_2 @ self.theta_2.T

    def propagate_forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the hidden layer a2 (constant included) and the output layer a3."""
        _, a_2, z_3 = self.scores(x)
        return a_2, self.sigmoid(z_3)

    def targets(self, y: np.ndarray) -> np.ndarray:
        """One row per example, with a single 1 at the position of its label."""
        return np.eye(self.output_layer_size)[np.ravel(y)]

    def cost(self, x: np.ndarray, y: np.ndarray) -> float:
        """Log loss, summed over the output units and averaged over the examples, plus penalty."""
        m = len(x)
        z_3 = self.scores(x)[2]
        # log(1 + e^z) - y z is the log loss of g(z), written so that it never takes log(0).
        loss = np.sum(np.logaddexp(0, z_3) - self.targets(y) * z_3) / m
        squares = np.sum(self.theta_1[:, 1:] ** 2) + np.sum(self.theta_2[:, 1:] ** 2)
        return float(loss + self._lambda / (2 * m) * squares)

    def propagate_backward(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The gradients of ``cost`` with respect to theta_1 and theta_2."""
        m = len(x)
        z_2, a_2, z_3 = self.scores(x)
        delta_3 = self.sigmoid(z_3) - self.targets(y)
        delta_2 = delta_3 @ self.theta_2[:, 1:] * self.sigmoid_gradient(z_2)

        # Each product sums delta_i * a_j over all examples.
        gradient_1 = delta_2.T @ x / m
        gradient_2 = delta_3.T @ a_2 / m
        gradient_1[:, 1:] += (
            self._lambda / m * self.theta_1[:, 1:]
        )  # the biases go free
        gradient_2[:, 1:] += self._lambda / m * self.theta_2[:, 1:]
        return gradient_1, gradient_2

    def get_weights(self) -> np.ndarray:
        """All weights in one long vector, as optimizers want them."""
        return np.concatenate([self.theta_1.ravel(), self.theta_2.ravel()])

    def set_weights(self, theta: np.ndarray) -> None:
        """The reverse of ``get_weights``."""
        first, second = np.split(theta, [self.theta_1.size])
        self.theta_1 = first.reshape(self.theta_1.shape)
        self.theta_2 = second.reshape(self.theta_2.shape)

    def optimize_theta(self, x: np.ndarray, y: np.ndarray) -> None:
        """Minimize the cost with L-BFGS, starting from the present weights."""

        def cost_and_gradient(theta):
            self.set_weights(theta)
            gradients = self.propagate_backward(x, y)
            return self.cost(x, y), np.concatenate([g.ravel() for g in gradients])

        def record(theta):
            self.set_weights(theta)
            self.cost_history.append(self.cost(x, y))

        self.cost_history = [self.cost(x, y)]
        result = minimize(
            cost_and_gradient,
            self.get_weights(),
            jac=True,
            method="L-BFGS-B",
            callback=record,
            options={
                "maxiter": self.max_iterations,
                "maxfun": 10 * self.max_iterations,
            },
        )
        self.set_weights(result.x)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.optimize_theta(x, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The label of the output unit with the largest value."""
        return np.argmax(self.propagate_forward(x)[1], axis=-1)
