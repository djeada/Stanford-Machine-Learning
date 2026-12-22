"""Recompute the numbers quoted in the note on linear regression with one variable."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("02_linear_regression")
X, Y = figures.X3, figures.Y3


def close(actual, expected, digits):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.51 * 10.0**-digits)


class ThreeHouses(unittest.TestCase):
    def test_slope_only(self):
        for slope, cost in (0, 1.5), (0.5, 0.25), (1, 1 / 6), (11 / 14, 1 / 16.8):
            self.assertAlmostEqual(figures.cost(np.array([0, slope]), X, Y), cost)
            self.assertAlmostEqual((14 * slope**2 - 22 * slope + 9) / 6, cost)
        close(1 / 16.8, 0.0595, 4)

    def test_two_steps(self):
        errors = X @ [1 / 6, 11 / 30] - Y
        close(errors, [-0.4667, -1.1, -0.7333], 4)
        close(X.T @ errors / 3, [-0.7667, -1.6222], 4)
        np.testing.assert_allclose(X.T @ -Y / 3, [-5 / 3, -11 / 3])
        # Updating theta_0 first changes the second derivative.
        self.assertAlmostEqual(-0.1 * np.mean((1 / 6 - Y) * X[:, 1]), 1 / 3)

    def test_table(self):
        path = figures.descend(X, Y, 0.1, 1000)
        table = {
            1: (0.1667, 0.3667, 0.327593),
            2: (0.2433, 0.5289, 0.094871),
            10: (0.3349, 0.6457, 0.035668),
            100: (0.5550, 0.5491, 0.028673),
            1000: (0.6667, 0.5000, 0.027778),
        }
        for step, (t0, t1, cost) in table.items():
            close(path[step], [t0, t1], 4)
            close(figures.cost(path[step], X, Y), cost, 6)
        self.assertLess(0.028673 / (1 / 36), 1.04)

    def test_exact(self):
        best = np.linalg.lstsq(X, Y, rcond=None)[0]
        np.testing.assert_allclose(best, [2 / 3, 1 / 2])
        np.testing.assert_allclose(X @ best, [7 / 6, 5 / 3, 13 / 6])
        self.assertAlmostEqual(figures.cost(best, X, Y), 1 / 36)

    def test_outlier(self):
        close(np.polyfit(X[:, 1], [1, 2, 8], 1), [3.5, -3.33], 2)

    def test_learning_rates(self):
        for alpha, factor in (0.05, 0.77), (0.35, -0.63), (0.45, -1.1), (3 / 14, 0):
            close(1 - 14 / 3 * alpha, factor, 2)
        flat, steep = np.linalg.eigvalsh(X.T @ X / 3)
        close([steep, flat], [5.55, 0.12], 2)
        close([2 / steep, 3 / 7], [0.36, 0.43], 2)
        close(1 - 0.1 * flat, 0.988, 3)
        self.assertEqual(np.ceil(np.log(0.01) / np.log(1 - 0.1 * flat)), 381)
        close(1 / steep, 0.18, 2)
        self.assertGreater(1 / flat, 8)
        self.assertAlmostEqual(np.linalg.det(X.T @ X / 3), X[:, 1].var())


class FoodTrucks(unittest.TestCase):
    def setUp(self):
        self.x, self.y = figures.trucks()
        self.best = np.linalg.lstsq(self.x, self.y, rcond=None)[0]
        self.walk = figures.descend(self.x, self.y, 0.01, 1500)[-1]

    def test_parameters_and_cost(self):
        self.assertEqual(len(self.y), 97)
        close(self.walk, [-3.63, 1.17], 2)
        close(self.best, [-3.90, 1.19], 2)
        close(figures.cost(np.zeros(2), self.x, self.y), 32.07, 2)
        close(figures.cost(self.walk, self.x, self.y), 4.483, 3)
        close(figures.cost(self.best, self.x, self.y), 4.477, 3)

    def test_predictions(self):
        for theta, small in (self.walk, 4520), (self.best, 2798):
            self.assertAlmostEqual(1e4 * theta @ [1, 3.5], small, delta=1)
            self.assertAlmostEqual(theta @ [1, 7], 4.5, delta=0.06)
        close(-self.best[0] / self.best[1], 3.3, 1)
        close(self.x[:, 1].min(), 5.0, 1)

    def test_residuals(self):
        residual = self.y - self.x @ self.best
        close(np.sqrt(np.mean(residual**2)), 3.0, 1)
        close(1 - residual.var() / self.y.var(), 0.70, 2)
        close([residual.max(), self.x[residual.argmax(), 1]], [14.2, 6.1], 1)


class Questions(unittest.TestCase):
    def test_four_houses(self):
        x, y = np.array([1, 1.5, 2, 2.5]), np.array([200, 260, 350, 390])
        dx, dy = x - x.mean(), y - y.mean()
        np.testing.assert_allclose(dx * dy, [75, 10, 12.5, 67.5])
        np.testing.assert_allclose([dx @ dx, dx @ dy / (dx @ dx)], [1.25, 132])

    def test_units(self):
        best = np.linalg.lstsq(X, 1e5 * Y, rcond=None)[0]
        np.testing.assert_allclose(best, [2e5 / 3, 5e4])
        np.testing.assert_allclose(figures.cost(best, X, 1e5 * Y), 1e10 / 36)

    def test_equal_sizes(self):
        x = np.array([[1.0, 2.0]] * 3)
        end = figures.descend(x, Y, 0.1, 500)[-1]
        self.assertAlmostEqual(end @ [1, 2], 5 / 3)
        self.assertAlmostEqual(figures.cost(end, x, Y), 1 / 9)


if __name__ == "__main__":
    unittest.main()
