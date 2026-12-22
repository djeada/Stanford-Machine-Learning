"""Check the code of exercise 4 against known results, finite differences and the course's results."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

EXERCISE = Path(__file__).resolve().parents[1] / "src/exercise_4"
NAMES = ["algorithms", "preprocessing", "postprocessing", "plots", "utils"]


def load(*names):
    """Import modules of this exercise; the other exercises use the same module names."""
    for name in NAMES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(EXERCISE / "src"))
    try:
        return [importlib.import_module(name) for name in names]
    finally:
        sys.path.pop(0)
        for name in NAMES:
            sys.modules.pop(name, None)


algorithms, preprocessing, postprocessing = load(
    "algorithms", "preprocessing", "postprocessing"
)


def central_differences(cost, theta, step=1e-5):
    """Slope of ``cost`` in the direction of every parameter."""
    slopes = np.empty(theta.size)
    for j in range(theta.size):
        nudge = np.zeros(theta.size)
        nudge[j] = step
        slopes[j] = (cost(theta + nudge) - cost(theta - nudge)) / (2 * step)
    return slopes


def digits():
    x, y = preprocessing.read_data(EXERCISE / "data/data.mat")
    return preprocessing.include_intercept(x), preprocessing.map_labels(y)


def supplied_network(lam):
    model = algorithms.NeuralNetwork(400, 25, 10, lam)
    model.theta_1, model.theta_2 = preprocessing.read_weights(
        EXERCISE / "data/weights.mat", ["Theta1", "Theta2"]
    )
    return model


class SuppliedWeights(unittest.TestCase):
    def test_cost(self):
        x, y = digits()
        self.assertAlmostEqual(supplied_network(0).cost(x, y), 0.287629, places=6)
        self.assertAlmostEqual(supplied_network(1).cost(x, y), 0.383770, places=6)

    def test_every_digit_can_be_answered(self):
        # predict() used to turn each 9 into a 0.
        x, y = digits()
        model = supplied_network(0)
        answers = np.array([model.predict(row) for row in x])
        self.assertEqual(set(answers.tolist()), set(range(10)))
        self.assertAlmostEqual(np.mean(answers == y.ravel()), 0.9752, places=4)


class Backpropagation(unittest.TestCase):
    def test_gradient(self):
        # g'(z) used to be evaluated at the activation g(z) instead of the score z.
        rng = np.random.default_rng(0)
        x = np.column_stack([np.ones(6), rng.normal(size=(6, 4))])
        y = rng.integers(0, 10, 6)
        for lam in (0, 3):
            model = algorithms.NeuralNetwork(4, 3, 10, lam)

            def cost(theta, model=model):
                model.theta_1 = theta[:15].reshape(3, 5)
                model.theta_2 = theta[15:].reshape(10, 4)
                return model.cost(x, y)

            theta = rng.normal(size=55)
            slopes = central_differences(cost, theta)
            cost(theta)
            gradient = np.concatenate(
                [g.ravel() for g in model.propagate_backward(x, y)]
            )
            np.testing.assert_allclose(gradient, slopes, atol=1e-8)

    def test_random_start_is_small_and_has_both_signs(self):
        model = algorithms.NeuralNetwork(400, 25, 10)
        self.assertLess(np.abs(model.theta_1).max(), 0.13)
        self.assertLess(abs(model.theta_1.mean()), 0.01)


class Training(unittest.TestCase):
    def test_learns_to_read(self):
        x, y = digits()
        train = np.arange(len(x)) % 5 > 0
        model = algorithms.NeuralNetwork(400, 25, 10, 1, max_iterations=100)
        model.fit(x[train], y[train])
        self.assertGreater(postprocessing.accuracy(x[train], y[train], model), 0.97)
        self.assertGreater(postprocessing.accuracy(x[~train], y[~train], model), 0.88)
        self.assertLess(model.cost_history[-1], 0.5)


if __name__ == "__main__":
    unittest.main()
