"""Check the code of exercise 2 against known results, finite differences and scikit-learn."""

import importlib
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

EXERCISE = Path(__file__).resolve().parents[1] / "src/exercise_2"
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


def exams():
    data = preprocessing.read_data(EXERCISE / "data/data1.txt")
    return preprocessing.include_intercept(data[:, :2]), data[:, 2]


def microchips():
    data = preprocessing.read_data(EXERCISE / "data/data2.txt")
    return preprocessing.FeatureMapper(6).map(data[:, 0], data[:, 1]), data[:, 2]


class Exams(unittest.TestCase):
    def setUp(self):
        self.x, self.y = exams()
        self.model = algorithms.LogisticRegression()

    def test_cost_at_zero(self):
        self.model.theta = np.zeros(3)
        self.assertAlmostEqual(self.model.cost(self.x, self.y), np.log(2), places=12)

    def test_fit(self):
        self.model.fit(self.x, self.y)
        np.testing.assert_allclose(
            self.model.theta, [-25.1613, 0.2062, 0.2015], atol=2e-4
        )
        self.assertAlmostEqual(self.model.cost(self.x, self.y), 0.2035, places=4)
        self.assertAlmostEqual(
            self.model.hypothesis_function([1, 45, 85]), 0.776, places=3
        )
        self.assertEqual(postprocessing.accuracy(self.x, self.y, self.model), 0.89)

    def test_cost_is_finite_for_a_large_score(self):
        self.model.theta = np.array([0.0, 100.0, 100.0])
        with np.errstate(all="ignore"):
            cost = self.model.cost(self.x, self.y)
        expected = np.mean((1 - self.y) * (self.x @ self.model.theta))
        self.assertAlmostEqual(cost, expected, places=6)


class Microchips(unittest.TestCase):
    def test_features(self):
        mapped = preprocessing.FeatureMapper(6).map(np.array([2.0]), np.array([3.0]))
        self.assertEqual(mapped.shape, (1, 28))
        np.testing.assert_allclose(mapped[0, :6], [1, 2, 3, 4, 6, 9])
        self.assertEqual(mapped[0, -1], 3**6)

    def test_gradient(self):
        x, y = microchips()
        model = algorithms.RegularizedLogisticRegression(5)

        def cost(theta):
            model.theta = theta
            return model.cost(x, y)

        theta = np.random.default_rng(0).normal(size=28)
        slopes = central_differences(cost, theta)
        model.theta = theta
        np.testing.assert_allclose(model.gradient(x, y), slopes, atol=1e-8)

    def test_fit_reaches_the_minimum(self):
        x, y = microchips()
        for lam, expected, accuracy in [(1, 0.5290, 0.831), (10, 0.6482, 0.746)]:
            model = algorithms.RegularizedLogisticRegression(lam)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x, y)
                reference = LogisticRegression(C=1 / lam, max_iter=10000, tol=1e-9)
                reference.fit(x[:, 1:], y)
            self.assertAlmostEqual(model.cost(x, y), expected, places=4)
            self.assertAlmostEqual(
                postprocessing.accuracy(x, y, model), accuracy, places=3
            )
            np.testing.assert_allclose(model.theta[1:], reference.coef_[0], atol=1e-3)

    def test_lambda_belongs_to_the_model_only(self):
        # fit() used to accept a second lambda and ignore it without a word.
        x, y = microchips()
        with self.assertRaises(TypeError):
            algorithms.RegularizedLogisticRegression(1).fit(x, y, _lambda=100)


if __name__ == "__main__":
    unittest.main()
