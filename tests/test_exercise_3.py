"""Check the code of exercise 3 against known results, finite differences and the course's results."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

EXERCISE = Path(__file__).resolve().parents[1] / "src/exercise_3"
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


algorithms, preprocessing, postprocessing, utils = load(
    "algorithms", "preprocessing", "postprocessing", "utils"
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
    return preprocessing.include_intercept(x), y


class OneVersusAll(unittest.TestCase):
    def test_gradient(self):
        rng = np.random.default_rng(1)
        x = np.column_stack([np.ones(20), rng.normal(size=(20, 5))])
        y, theta = rng.integers(0, 2, 20).astype(float), rng.normal(size=6)
        model = algorithms.MulticlassLogisticRegression(3)
        slopes = central_differences(lambda t: model.compute_cost(t, x, y), theta)
        np.testing.assert_allclose(
            model.compute_gradient(theta, x, y), slopes, atol=1e-8
        )

    def test_returns_the_labels_it_was_given(self):
        # The file calls the zero 10. Without map_labels the answers must be 1 to 10.
        x, y = digits()
        model = algorithms.MulticlassLogisticRegression(1)
        model.fit(x[::5], y[::5])
        accuracy = np.mean(model.predict(x[::5]) == np.ravel(y[::5]))
        self.assertGreater(accuracy, 0.94)

    def test_accuracy_after_fifty_iterations(self):
        x, y = digits()
        y = preprocessing.map_labels(y)
        model = algorithms.MulticlassLogisticRegression(0.1)
        model.fit(x, y)
        self.assertAlmostEqual(postprocessing.accuracy(x, y, model), 0.951, delta=0.005)


class Network(unittest.TestCase):
    def test_supplied_weights(self):
        x, y = digits()
        y = preprocessing.map_labels(y)
        model = algorithms.NeuralNetwork(400, 25, 10)
        model.theta_1, model.theta_2 = preprocessing.read_weights(
            EXERCISE / "data/weights.mat", ["Theta1", "Theta2"]
        )
        self.assertAlmostEqual(postprocessing.accuracy(x, y, model), 0.9752, places=4)
        self.assertEqual(postprocessing.confusion_matrix(x, y, model).sum(), 5000)

    def test_gradient_of_one_example(self):
        model = algorithms.NeuralNetwork(4, 3, 10)
        row, target = np.array([1, 0.5, -1, 2, 0.3]), np.eye(10)[2]

        def cost(theta):
            model.theta_1, model.theta_2 = (
                theta[:15].reshape(3, 5),
                theta[15:].reshape(10, 4),
            )
            output = model.propagate_forward(row)[1]
            return -np.sum(target * np.log(output) + (1 - target) * np.log(1 - output))

        theta = np.random.default_rng(0).normal(size=55)
        slopes = central_differences(cost, theta)
        cost(theta)
        gradients = model.propagate_backward(row, target, *model.propagate_forward(row))
        np.testing.assert_allclose(
            np.concatenate([g.ravel() for g in gradients]), slopes, atol=1e-8
        )

    def test_fit_learns(self):
        x, y = digits()
        y = preprocessing.map_labels(y)
        model = algorithms.NeuralNetwork(400, 25, 10)
        model.fit(x[::5], y[::5], iterations=10)
        self.assertGreater(postprocessing.accuracy(x[::5], y[::5], model), 0.85)


class RandomRows(unittest.TestCase):
    def test_no_row_twice(self):
        rows = utils.select_n_random_rows(np.zeros((40, 2)), 40)
        self.assertEqual(sorted(rows), list(range(40)))


if __name__ == "__main__":
    unittest.main()
