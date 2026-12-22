"""Recompute the numbers quoted in the note on regression with several variables."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("04_linear_regression_multiple_variables")
with_ones, solve = figures.with_ones, figures.least_squares


def close(actual, expected, digits):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.51 * 10.0**-digits)


class Flats(unittest.TestCase):
    def setUp(self):
        self.x, self.y = with_ones(figures.FLATS), figures.FLAT_PRICES
        self.z = with_ones(figures.standardize(figures.FLATS))

    def test_gradient_and_normal_equation(self):
        np.testing.assert_allclose(-self.x.T @ self.y / 4, [-13.5, -20.75, -215])
        np.testing.assert_array_equal(
            self.x.T @ self.x, [[4, 6, 60], [6, 10, 90], [60, 90, 1000]]
        )
        np.testing.assert_array_equal(self.x.T @ self.y, [54, 83, 860])
        np.testing.assert_allclose(self.x.T @ self.x @ [3, 2, 0.5], [54, 83, 860])

    def test_raw_descent(self):
        hessian = self.x.T @ self.x / 4
        close(2 / np.linalg.eigvalsh(hessian)[-1], 0.0079, 4)
        theta, target, steps = np.zeros(3), np.array([3, 2, 0.5]), 0
        while abs(theta - target).max() >= 0.01:
            theta = theta - 0.007 * (hessian @ theta - self.x.T @ self.y / 4)
            steps += 1
            if steps == 1000:
                close(theta, [1.52, 2.44, 0.55], 2)
        self.assertAlmostEqual(steps, 16034, delta=2)
        np.testing.assert_allclose(figures.FLATS.var(0), [0.25, 25])

    def test_scaling(self):
        np.testing.assert_allclose(self.z[:, 1:], [[-1, -1], [1, -1], [-1, 1], [1, 1]])
        np.testing.assert_allclose(self.z.T @ self.z / 4, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(self.z.T @ self.y / 4, [13.5, 1, 2.5])
        self.assertEqual(13.5 + 3 * 1 + 3 * 2.5, 24)

    def test_range_scaling_and_integers(self):
        size = np.array([2000, 1600, 2400, 3000])
        scaled = (size - size.mean()) / np.ptp(size)
        close(scaled, [-0.18, -0.46, 0.11, 0.54], 2)
        size[:] = scaled
        np.testing.assert_array_equal(size, 0)


class Houses(unittest.TestCase):
    def setUp(self):
        self.features, self.y = figures.houses()
        self.x = with_ones(self.features)
        self.z = with_ones(figures.standardize(self.features))

    def test_learning_rates(self):
        correlation = np.corrcoef(self.features.T)[0, 1]
        close(correlation, 0.56, 2)
        curvature = np.linalg.eigvalsh(self.z.T @ self.z / 47)
        np.testing.assert_allclose(curvature, [1 - correlation, 1, 1 + correlation])
        close(2 / curvature[-1], 1.28, 2)
        close(1e7 * 2 / np.linalg.eigvalsh(self.x.T @ self.x / 47)[-1], 4, 0)
        j = figures.costs(figures.descend(self.z, self.y, 1.35, 10), self.z, self.y)
        close(j[[0, 1, 2, 10]], [65592, 14433, 9127, 32974], 0)
        self.assertGreater(j[3], j[2])
        slow = figures.costs(figures.descend(self.z, self.y, 0.1, 2), self.z, self.y)
        self.assertGreater(slow[2], j[2])

    def test_bedrooms(self):
        theta = solve(self.x, 1000 * self.y)
        close(theta[[0, 2]], [89598, -8738], 0)
        close(theta[1], 139.21, 2)
        close(theta @ [1, 1650, 3], 293081, 0)
        close(np.polyfit(self.features[:, 1], self.y, 1)[0], 73, 0)
        residual = self.y - self.x @ theta / 1000
        variance = residual @ residual / 44 * np.linalg.inv(self.x.T @ self.x)
        close(np.sqrt(variance[2, 2]), 15, 0)

    def test_added_variable_slope(self):
        size = self.x[:, :2]
        beds = self.features[:, 1] - size @ solve(size, self.features[:, 1])
        price = self.y - size @ solve(size, self.y)
        self.assertAlmostEqual(beds @ price / (beds @ beds), solve(self.x, self.y)[2])

    def test_standardized_prediction(self):
        theta = solve(self.z, self.y)
        close(theta, [340.413, 109.448, -6.578], 3)
        close(self.features.mean(0), [2000.68, 3.1702], 2)
        close(self.features.std(0), [786.20, 0.75284], 2)
        z = (np.array([1650, 3]) - self.features.mean(0)) / self.features.std(0)
        close(z, [-0.4460, -0.2261], 4)
        close(theta @ [1, *z], 293.08, 2)

    def test_polynomials(self):
        size = self.features[:, 0]
        fitted, left_out = {}, {}
        for degree in range(1, 9):
            p = figures.polynomial(size, degree)
            fitted[degree] = np.sqrt(np.mean((self.y - p @ solve(p, self.y)) ** 2))
            left_out[degree] = figures.loo_rmse(p, self.y)
        close([fitted[1], fitted[8]], [64.2, 58.2], 1)
        close([left_out[1], left_out[6]], [67.1, 63.9], 1)
        close(left_out[8], 518, 0)
        self.assertEqual(min(left_out, key=left_out.get), 6)
        largest = size.argmax()
        p, keep = figures.polynomial(size, 8), np.arange(47) != largest
        miss = self.y[largest] - p[largest] @ solve(p[keep], self.y[keep])
        self.assertGreater(miss**2 / (47 * left_out[8] ** 2), 0.9)


class OtherNumbers(unittest.TestCase):
    def test_four_houses_five_parameters(self):
        x = with_ones(
            np.array(
                [[2104, 5, 1, 45], [1416, 3, 2, 40], [1534, 3, 2, 30], [852, 2, 1, 36]]
            )
        )
        y = np.array([460, 232, 315, 178])
        theta = solve(x, y)
        self.assertEqual(np.linalg.matrix_rank(x), 4)
        np.testing.assert_allclose(x @ theta, y)
        close(theta[[0, 2, 3, 4]], [188.4, -56.1, -93.0, -3.7], 1)
        close(theta[1], 0.39, 2)

    def test_memory(self):
        self.assertEqual(10_000**2 * 8, 800 * 10**6)

    def test_correlated_features(self):
        curvature = np.linalg.eigvalsh([[1, 0.99], [0.99, 1]])
        np.testing.assert_allclose(curvature, [0.01, 1.99])
        close(2 / 1.99, 1.005, 3)
        close(np.log(0.01) / np.log(0.99), 458.2, 1)


if __name__ == "__main__":
    unittest.main()
