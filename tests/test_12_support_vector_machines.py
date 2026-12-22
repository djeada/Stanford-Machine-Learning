"""Recomputes the numbers quoted in note 12."""

import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.svm import SVC

DATA = Path(__file__).resolve().parents[1] / "src/exercise_6/data"


def street(X, y, C=1e6):
    model = SVC(kernel="linear", C=C, tol=1e-8).fit(X, y)
    return model, 2 / np.linalg.norm(model.coef_)


class Losses(unittest.TestCase):
    def test_table(self):
        z = np.array([-2, 0, 0.5, 1, 2])
        logistic = [2.127, 0.693, 0.474, 0.313, 0.127]
        np.testing.assert_allclose(np.log1p(np.exp(-z)), logistic, atol=0.0005)
        np.testing.assert_allclose(np.maximum(0, 1 - z), [3, 1, 0.5, 0, 0])


class ThreePoints(unittest.TestCase):
    X, y = np.array([[1, 0], [0, 1], [2, 2]]), np.array([0, 0, 1])

    def test_narrow_street(self):
        np.testing.assert_allclose(self.X @ [2, 0] - 3, [-1, -3, 1])

    def test_widest_street(self):
        for C in (4 / 9 + 1e-3, 1e3):
            model, width = street(self.X, self.y, C)
            np.testing.assert_allclose(model.coef_[0], [2 / 3, 2 / 3], atol=1e-5)
            self.assertAlmostEqual(model.intercept_[0], -5 / 3, places=4)
            self.assertAlmostEqual(width, 2.12, delta=0.005)
        self.assertAlmostEqual(np.hypot(1.5, 1.5), 2.12, delta=0.005)
        self.assertAlmostEqual(np.sqrt(8) / 3, 0.943, delta=0.0005)
        self.assertGreater(street(self.X, self.y, 0.3)[1], 2.13)

    def test_alphas(self):
        alpha, s = np.array([2, 2, 4]) / 9, np.array([-1, -1, 1])
        np.testing.assert_allclose((alpha * s) @ self.X, [2 / 3, 2 / 3])
        self.assertAlmostEqual(alpha @ s, 0)

    def test_fourth_point(self):
        self.assertAlmostEqual(2 / 3 * 6 - 5 / 3, 2.33, delta=0.005)
        far, width = street(np.vstack([self.X, [5, 1]]), [0, 0, 1, 1])
        np.testing.assert_allclose(far.coef_[0], [2 / 3, 2 / 3], atol=1e-5)
        near, width = street(np.vstack([self.X, [1.5, 1.5]]), [0, 0, 1, 1])
        np.testing.assert_allclose(
            [*near.coef_[0], near.intercept_[0]], [1, 1, -2], atol=1e-5
        )
        self.assertAlmostEqual(width, 1.41, delta=0.005)


class CourseData(unittest.TestCase):
    def test_outlier(self):
        mat = loadmat(DATA / "data1.mat")
        X, y = mat["X"], mat["y"][:, 0]
        for C, expected, mistakes in ((0.1, 1.58, 1), (1, 0.78, 1), (100, 0.14, 0)):
            model, width = street(X, y, C)
            self.assertAlmostEqual(width, expected, delta=0.005)
            self.assertEqual(np.sum(model.predict(X) != y), mistakes)

    def test_sigma(self):
        mat = loadmat(DATA / "data3.mat")
        X, y, X_cv, y_cv = mat["X"], mat["y"][:, 0], mat["Xval"], mat["yval"][:, 0]
        self.assertEqual((len(X), len(X_cv)), (211, 200))
        for sigma, wrong, wrong_cv, vectors in (
            (0.03, 1, 9.5, 206),
            (0.1, 11, 3.5, 98),
            (1, 20, 7.5, 106),
        ):
            model = SVC(C=1, gamma=1 / (2 * sigma**2)).fit(X, y)
            self.assertAlmostEqual(np.sum(model.predict(X) != y), wrong, delta=1)
            self.assertAlmostEqual(
                100 * np.mean(model.predict(X_cv) != y_cv), wrong_cv, delta=0.5
            )
            self.assertAlmostEqual(len(model.support_), vectors, delta=2)
        self.assertAlmostEqual(100 * 11 / 211, 5.2, delta=0.05)


class Kernels(unittest.TestCase):
    def test_landmarks(self):
        marks = np.array([[1, 3], [4, 2.6], [2.5, 0.7]])

        def f(x):
            return np.exp(-np.sum((marks - x) ** 2, axis=1) / 2)

        np.testing.assert_allclose(f([1.4, 2.8])[:2], [0.905, 0.033], atol=0.0005)
        np.testing.assert_allclose(f([2.5, 1])[:2], [0.044, 0.090], atol=0.0005)
        self.assertAlmostEqual(f([1.4, 2.8])[:2].sum() - 0.5, 0.438, delta=0.0005)
        self.assertAlmostEqual(f([2.5, 1])[:2].sum() - 0.5, -0.366, delta=0.0005)
        np.testing.assert_allclose(np.exp([-1 / 2, -9 / 2]), [0.61, 0.011], atol=0.005)

    def test_quadratic(self):
        def phi(a, b):
            return np.array([a * a, np.sqrt(2) * a * b, b * b])

        np.testing.assert_allclose(phi(1, 2) * phi(3, 1), [9, 12, 4])
        self.assertEqual((1 * 3 + 2 * 1) ** 2, 25)
        self.assertEqual(1000 * 1001 // 2, 500500)

    def test_xor(self):
        alpha = 1 / (1 - np.exp(-2)) ** 2
        self.assertAlmostEqual(alpha, 1.3375, delta=0.00005)
        np.testing.assert_allclose(np.exp([-2, -4]), [0.135, 0.018], atol=0.0005)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        model = SVC(gamma=2, C=10, tol=1e-9).fit(X, [0, 1, 1, 0])
        np.testing.assert_allclose(np.abs(model.dual_coef_), alpha, atol=1e-5)
        self.assertAlmostEqual(model.decision_function([[0.5, 0.5]])[0], 0, places=5)

    def test_scaling_of_C(self):
        mat = loadmat(DATA / "data1.mat")
        X, y = mat["X"], mat["y"][:, 0]
        a, b = street(X, y, 1)[0], street(100 * X, y, 1e-4)[0]
        np.testing.assert_allclose(a.coef_, 100 * b.coef_, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
