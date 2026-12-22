"""Recompute the numbers quoted in the linear algebra review."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("03_review_of_linear_algebra")
X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
Y = np.array([1.0, 2.0, 2.0])


class Products(unittest.TestCase):
    def test_sum_and_scalar(self):
        total = np.array([[1, 0], [2, 5]]) + 3 * np.array([[4, 1], [0, 2]])
        np.testing.assert_array_equal(total, [[13, 3], [2, 11]])

    def test_houses(self):
        prices = figures.HOUSES @ figures.RULES
        np.testing.assert_allclose(prices[:, 0], [486, 314, 343.5, 173])
        np.testing.assert_allclose(prices[1, 2], 416.4)
        columns = -40 * figures.HOUSES[:, 0] + 0.25 * figures.HOUSES[:, 1]
        np.testing.assert_allclose(columns, prices[:, 0])

    def test_order(self):
        a, b = figures.TURN, figures.STRETCH
        np.testing.assert_array_equal(a @ b, [[0, -1], [2, 0]])
        np.testing.assert_array_equal(b @ a, [[0, -2], [1, 0]])
        np.testing.assert_array_equal((a @ b).T, b.T @ a.T)

    def test_brackets(self):
        n = 1000
        self.assertAlmostEqual((n**3 + n**2) / 1e9, 1, delta=0.01)
        self.assertEqual(2 * n**2, 2_000_000)


class Projection(unittest.TestCase):
    def test_normal_equations(self):
        np.testing.assert_array_equal(X.T @ X, [[3, 6], [6, 14]])
        np.testing.assert_array_equal(X.T @ Y, [5, 11])
        self.assertAlmostEqual(np.linalg.det(X.T @ X), 6)
        theta = np.array([[14, -6], [-6, 3]]) / 6 @ [5, 11]
        np.testing.assert_allclose(theta, [2 / 3, 1 / 2])
        residual = Y - X @ theta
        np.testing.assert_allclose(residual, [-1 / 6, 1 / 3, -1 / 6])
        np.testing.assert_allclose(X.T @ residual, 0, atol=1e-12)

    def test_projection_matrix(self):
        p = X @ np.linalg.inv(X.T @ X) @ X.T
        np.testing.assert_allclose(
            p, np.array([[5, 2, -1], [2, 2, 2], [-1, 2, 5]]) / 6, atol=1e-12
        )
        np.testing.assert_allclose(p @ p, p, atol=1e-12)
        np.testing.assert_allclose(p @ Y, [7 / 6, 5 / 3, 13 / 6])


class Conditioning(unittest.TestCase):
    def test_repeated_column(self):
        twice = np.c_[X, X[:, 1]]
        self.assertEqual(np.linalg.matrix_rank(twice), 2)
        shortest = np.linalg.lstsq(twice, Y, rcond=None)[0]
        np.testing.assert_allclose(shortest, [2 / 3, 1 / 4, 1 / 4])
        for slopes in (0.5, 0), (10.25, -9.75):
            np.testing.assert_allclose(twice @ [2 / 3, *slopes], twice @ shortest)

    def test_shifted_right_side(self):
        clear, close = np.array([[1, 1], [1, -1]]), np.array([[1, 1], [1, 1.01]])
        np.testing.assert_allclose(np.linalg.solve(clear, [2, 0.01]), [1.005, 0.995])
        np.testing.assert_allclose(np.linalg.solve(close, [2, 2.01]), [1, 1])
        np.testing.assert_allclose(np.linalg.solve(close, [2, 2.02]), [0, 2], atol=1e-9)
        self.assertAlmostEqual(np.linalg.cond(clear), 1)
        self.assertAlmostEqual(np.linalg.cond(close), 402, delta=0.5)
        self.assertAlmostEqual(np.linalg.cond(X), 6.8, delta=0.05)
        self.assertAlmostEqual(np.linalg.cond(X.T @ X), 46, delta=0.5)


class Questions(unittest.TestCase):
    def test_inverse(self):
        inverse = np.linalg.inv([[3, 4], [2, 16]])
        np.testing.assert_allclose(inverse, [[0.4, -0.1], [-0.05, 0.075]])

    def test_repeated_rows(self):
        x, y = np.r_[X, X], np.r_[Y, Y]
        np.testing.assert_allclose(x.T @ x, 2 * X.T @ X)
        np.testing.assert_allclose(np.linalg.solve(x.T @ x, x.T @ y), [2 / 3, 1 / 2])

    def test_memory(self):
        self.assertEqual((10**6) ** 2 * 8, 8 * 10**12)


if __name__ == "__main__":
    unittest.main()
