"""Check the code of exercise 1 against known results, finite differences and scikit-learn."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

EXERCISE = Path(__file__).resolve().parents[1] / "src/exercise_1"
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


algorithms, preprocessing = load("algorithms", "preprocessing")


def central_differences(cost, theta, step=1e-5):
    """Slope of ``cost`` in the direction of every parameter."""
    slopes = np.empty(theta.size)
    for j in range(theta.size):
        nudge = np.zeros(theta.size)
        nudge[j] = step
        slopes[j] = (cost(theta + nudge) - cost(theta - nudge)) / (2 * step)
    return slopes


def food_trucks():
    data = preprocessing.read_data(EXERCISE / "data/data1.txt")
    x, y = preprocessing.split_input_output(data, (0,), (1,))
    return preprocessing.include_intercept(x), y


def houses():
    data = preprocessing.read_data(EXERCISE / "data/data2.txt")
    x, y = preprocessing.split_input_output(data, (0, 1), (2,))
    return preprocessing.include_intercept(x), y


class GradientDescent(unittest.TestCase):
    def setUp(self):
        self.x, self.y = food_trucks()
        self.model = algorithms.LinearRegressionGD()

    def test_cost_at_two_points(self):
        for theta, expected in [([0, 0], 32.0727), ([-1, 2], 54.2425)]:
            self.model.theta = np.array(theta)
            self.assertAlmostEqual(self.model.cost(self.x, self.y), expected, places=4)

    def test_gradient(self):
        def cost(theta):
            self.model.theta = theta
            return self.model.cost(self.x, self.y)

        theta = np.array([-1.0, 2.0])
        slopes = central_differences(cost, theta)
        self.model.theta = theta
        np.testing.assert_allclose(
            self.model.gradient(self.x, self.y), slopes, rtol=1e-7
        )

    def test_starts_at_zero_and_reaches_the_known_point(self):
        self.model.fit(self.x, self.y)
        np.testing.assert_allclose(self.model.theta, [-3.6303, 1.1664], atol=1e-4)
        self.assertAlmostEqual(self.model.cost(self.x, self.y), 4.4834, places=4)
        self.assertAlmostEqual(1e4 * self.model.predict([1, 3.5]), 4519.77, places=1)

    def test_history_keeps_every_step(self):
        self.model.fit(self.x, self.y)
        path = np.array(self.model.theta_history)
        self.assertGreater(np.ptp(path[:, 0]), 3)
        self.model.theta = path[10]
        self.assertAlmostEqual(
            self.model.cost(self.x, self.y), self.model.cost_history[10]
        )

    def test_second_fit_starts_a_new_history(self):
        self.model.fit(self.x, self.y)
        length = len(self.model.cost_history)
        self.model.fit(self.x, self.y)
        self.assertEqual(len(self.model.cost_history), length)


class NormalEquation(unittest.TestCase):
    def test_houses_agree_with_scikit_learn(self):
        x, y = houses()
        model = algorithms.LinearRegressionNE()
        model.fit(x, y)
        reference = LinearRegression().fit(x[:, 1:], y)
        np.testing.assert_allclose(model.theta[1:], reference.coef_, rtol=1e-6)
        self.assertAlmostEqual(model.theta[0], reference.intercept_, delta=0.01)
        self.assertAlmostEqual(model.predict([1, 1650, 3]), 293081.46, places=1)

    def test_repeated_column(self):
        x, y = food_trucks()
        best, model = algorithms.LinearRegressionNE(), algorithms.LinearRegressionNE()
        best.fit(x, y)
        repeated = np.column_stack([x, 2 * x[:, 1]])
        model.fit(repeated, y)
        np.testing.assert_allclose(model.predict(repeated), best.predict(x), atol=1e-6)


class Printing(unittest.TestCase):
    def test_all_terms_with_their_signs(self):
        model = algorithms.LinearRegressionNE()
        model.theta = np.array([1.0, -2.0, 3.0])
        self.assertEqual(str(model), "y = 1.00 - 2.00x1 + 3.00x2")


class Normalizer(unittest.TestCase):
    def test_houses(self):
        x, _ = houses()
        scaler = preprocessing.FeatureNormalizer(x, excluded_columns=(0,))
        scaled = scaler.normalize(x)
        np.testing.assert_allclose(scaled.mean(axis=0), [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(scaled.std(axis=0), [0, 1, 1], atol=1e-12)
        np.testing.assert_allclose(scaler.denormalize(scaled), x)

    def test_constant_column(self):
        x = np.column_stack([np.full(3, 0.1), [1.0, 2.0, 3.0]])
        scaler = preprocessing.FeatureNormalizer(x)
        np.testing.assert_allclose(scaler.normalize(x)[:, 0], 0, atol=1e-12)
        self.assertLess(abs(scaler.normalize(np.array([0.2, 2.0]))[0]), 1)


if __name__ == "__main__":
    unittest.main()
