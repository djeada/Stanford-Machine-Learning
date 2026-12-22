"""Recompute the numbers quoted in the note on regularization."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("07_regularization")


def close(actual, expected, digits):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.51 * 10.0**-digits)


def ridge(x, y, lam, penalty=None):
    X = np.column_stack([np.ones(len(x)), x])
    if penalty is None:
        penalty = np.diag([0.0] + [1.0] * (X.shape[1] - 1))
    return np.linalg.solve(X.T @ X + lam * penalty, X.T @ y)


class ThreePoints(unittest.TestCase):
    x, y = np.array([-1.0, 0, 1]), np.array([1.0, 3, 5])

    def test_slopes(self):
        for lam, slope in [(0, 2), (2, 1), (8, 0.4), (100, 0.039)]:
            close(ridge(self.x, self.y, lam), [3, slope], 3)

    def test_lasso(self):
        for lam, slope in [(2, 1.5), (4, 1), (8, 0), (12, 0)]:
            model = Lasso(alpha=lam / 6).fit(self.x[:, None], self.y)
            np.testing.assert_allclose(model.coef_, slope, atol=1e-6)

    def test_centimetres(self):
        close(ridge(100 * self.x, self.y, 2)[1], 0.019998, 6)

    def test_questions(self):
        close(ridge(np.tile(self.x, 2), np.tile(self.y, 2), 2)[1], 1.33, 2)
        twins = np.column_stack([self.x, self.x])
        np.testing.assert_allclose(ridge(twins, self.y, 2)[1:], 2 / 3)
        everything = np.eye(2)
        np.testing.assert_allclose(ridge(self.x, self.y, 2, everything)[0], 1.8)
        np.testing.assert_allclose(
            ridge(self.x, self.y + 1000, 2, everything)[0], 601.8
        )


class Microchips(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, b, cls.y = figures.microchips()
        cls.X = figures.monomials(a, b)

    def test_data(self):
        self.assertEqual(self.X.shape, (118, 28))
        self.assertLess(np.abs(self.X[:, 1:3]).max(), 1.2)

    def test_no_penalty(self):
        theta = figures.fit(self.X, self.y, 0)
        close(np.mean((self.X @ theta >= 0) == self.y), 0.89, 2)
        self.assertTrue(3500 < np.abs(theta[1:]).max() < 5000)
        self.assertGreater(figures.cross_validated_loss(self.X, self.y, 0, 1), 10)

    def test_table(self):
        for lam, largest, digits, train, held_out in [
            (0.0001, 72, 0, 0.279, 0.66),
            (0.01, 6.7, 1, 0.317, 0.44),
            (0.1, 4.2, 1, 0.352, 0.42),
            (1, 2.0, 1, 0.462, 0.50),
            (100, 0.06, 2, 0.680, 0.68),
        ]:
            theta = figures.fit(self.X, self.y, lam)
            close(np.abs(theta[1:]).max(), largest, digits)
            close(figures.log_loss(theta, self.X, self.y), train, 3)
            # The random folds may differ between NumPy versions.
            loss = figures.cross_validated_loss(self.X, self.y, lam)
            self.assertAlmostEqual(loss, held_out, delta=0.04 if lam < 0.001 else 0.015)

    def test_broad_minimum(self):
        losses = [
            figures.cross_validated_loss(self.X, self.y, lam)
            for lam in (0.03, 0.1, 0.3, 10)
        ]
        self.assertLess(max(losses[:3]) - min(losses[:3]), 0.03)
        self.assertAlmostEqual(losses[3], 0.63, delta=0.01)

    def test_c_is_one_over_lambda(self):
        library = LogisticRegression(C=1 / 0.5, tol=1e-8, max_iter=10000)
        library.fit(self.X[:, 1:], self.y)
        theta = figures.fit(self.X, self.y, 0.5)
        np.testing.assert_allclose(library.coef_[0], theta[1:], atol=1e-3)


class Diabetes(unittest.TestCase):
    def test_correlated_features(self):
        data = load_diabetes(scaled=False)
        X = (data.data - data.data.mean(0)) / data.data.std(0)
        self.assertEqual(X.shape, (442, 10))
        close(np.corrcoef(X[:, 4], X[:, 5])[0, 1], 0.90, 2)
        close(ridge(X, data.target, 0)[5:7], [-37.7, 22.7], 1)
        close(Ridge(alpha=10).fit(X, data.target).coef_[4:6], [-11.3, 1.8], 1)
        self.assertEqual(Lasso(alpha=1).fit(X, data.target).coef_[5], 0)
        strong = Lasso(alpha=40).fit(X, data.target).coef_
        self.assertEqual(np.flatnonzero(strong).tolist(), [2, 8])  # body mass index, s5


if __name__ == "__main__":
    unittest.main()
