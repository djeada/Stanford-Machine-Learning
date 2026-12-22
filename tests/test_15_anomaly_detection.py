"""Recomputes the numbers quoted in note 15."""

import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import chi2, norm

SRC = Path(__file__).resolve().parents[1] / "src"
mat = loadmat(SRC / "exercise_8/data/data1.mat")
X, X_cv, y_cv = mat["X"], mat["Xval"], mat["yval"][:, 0]


def density(Z, data):
    return norm.pdf(Z, data.mean(axis=0), data.std(axis=0)).prod(axis=1)


def judge(p, y, epsilon):
    flagged = p < epsilon
    tp, fp = int(np.sum(flagged & (y == 1))), int(np.sum(flagged & (y == 0)))
    return tp, fp, 2 * tp / (flagged.sum() + y.astype(int).sum())


class Engines(unittest.TestCase):
    def test_hand_example(self):
        data = np.array([[1.1, 2.2], [1.3, 2.1], [1.2, 2.3], [1.1, 2.4]])
        np.testing.assert_allclose(data.mean(axis=0), [1.175, 2.25])
        np.testing.assert_allclose(data.var(axis=0), [0.006875, 0.0125])
        factors = norm.pdf([1.2, 2.2], data.mean(axis=0), data.std(axis=0))
        np.testing.assert_allclose(factors, [4.597, 3.229], atol=0.0015)
        peaks = 1 / np.sqrt(2 * np.pi * data.var(axis=0))
        np.testing.assert_allclose(peaks, [4.811, 3.568], atol=0.0006)
        self.assertAlmostEqual(0.025**2 / (2 * 0.006875), 0.0455, delta=0.0001)
        self.assertAlmostEqual(factors.prod(), 14.84, delta=0.005)


class Servers(unittest.TestCase):
    p = density(X_cv, X)

    def test_fit(self):
        self.assertEqual((len(X), len(X_cv), int(y_cv.sum())), (307, 307, 9))
        np.testing.assert_allclose(X.mean(axis=0), [14.11, 15.00], atol=0.005)
        np.testing.assert_allclose(X.var(axis=0), [1.83, 1.71], atol=0.005)
        self.assertEqual(np.sum(density(X, X) < 1e-4), 6)

    def test_epsilon(self):
        for epsilon in (1.7e-5, 1e-4, 4.98e-4):
            self.assertEqual(judge(self.p, y_cv, epsilon), (7, 0, 0.875))
        self.assertEqual(judge(self.p, y_cv, 1.6e-5)[0], 6)
        self.assertEqual(judge(self.p, y_cv, 5.0e-4)[1], 1)
        self.assertEqual(judge(self.p, y_cv, 1e-6)[:2], (4, 0))
        self.assertAlmostEqual(judge(self.p, y_cv, 1e-6)[2], 0.615, delta=0.0005)
        best = max(judge(self.p, y_cv, t)[2] for t in np.unique(self.p))
        self.assertEqual(best, 0.875)

    def test_missed_servers(self):
        missed = X_cv[(y_cv == 1) & (self.p >= 1e-4)]
        missed = missed[np.argsort(-missed[:, 0])]
        np.testing.assert_allclose(missed, [[14.9, 14.9], [13.6, 14.0]], atol=0.06)
        needed = self.p[y_cv == 1].max()
        self.assertAlmostEqual(needed, 0.077, delta=0.0005)
        self.assertAlmostEqual(density(X.mean(axis=0)[None], X)[0], 0.090, delta=0.0005)
        self.assertGreater(np.mean(self.p <= needed), 0.7)

    def test_second_data_set(self):
        big = loadmat(SRC / "exercise_8/data/data2.mat")
        p, y = density(big["Xval"], big["X"]), big["yval"][:, 0]
        grid = np.linspace(p.min(), p.max(), 1001)
        epsilon = max(grid, key=lambda t: judge(p, y, t)[2])
        self.assertAlmostEqual(epsilon / 1.38e-18, 1, delta=0.005)
        self.assertEqual(judge(p, y, epsilon)[:2], (8, 8))
        self.assertAlmostEqual(judge(p, y, epsilon)[2], 0.615, delta=0.0005)
        epsilon = max(np.sort(p), key=lambda t: judge(p, y, t)[2])
        self.assertAlmostEqual(epsilon / 6.4e-21, 1, delta=0.01)
        self.assertEqual(judge(p, y, epsilon), (6, 0, 0.75))

    def test_contamination(self):
        clean = X[density(X, X) >= 1e-4]
        np.testing.assert_allclose(clean.var(axis=0), [0.94, 0.85], atol=0.005)
        self.assertAlmostEqual(np.corrcoef(clean.T)[0, 1], 0.36, delta=0.005)
        self.assertAlmostEqual(np.corrcoef(X.T)[0, 1], -0.13, delta=0.005)


class WordCounts(unittest.TestCase):
    def test_long_tail(self):
        n = (
            loadmat(SRC / "exercise_6/data/spamTrain.mat")["X"]
            .sum(axis=1)
            .astype(float)
        )
        n = n[n > 0]

        def beyond(v):
            return 100 * np.mean(v > v.mean() + 3 * v.std())

        self.assertAlmostEqual(beyond(n), 2.5, delta=0.05)
        self.assertEqual(beyond(np.log(n)), 0)
        self.assertAlmostEqual(100 * norm.sf(3), 0.13, delta=0.006)
        self.assertGreater(np.sum(n > 400), 40)


class SixMachines(unittest.TestCase):
    data = np.array(
        [[0.5, 1.2], [0.6, 1.4], [0.8, 1.3], [0.7, 1.5], [0.9, 1.7], [0.6, 1.3]]
    )

    def test_covariance(self):
        mu, S = self.data.mean(axis=0), np.cov(self.data.T, bias=True)
        np.testing.assert_allclose(mu, [0.6833, 1.4], atol=5e-5)
        np.testing.assert_allclose(
            S, [[0.01806, 0.01667], [0.01667, 0.02667]], atol=5e-6
        )
        self.assertAlmostEqual(np.linalg.det(S), 0.0002037, delta=5e-8)
        np.testing.assert_allclose(
            np.linalg.inv(S), [[130.9, -81.8], [-81.8, 88.6]], atol=0.05
        )
        d = np.array([0.85, 1.2]) - mu
        np.testing.assert_allclose(d / np.sqrt(np.diag(S)), [1.24, -1.22], atol=0.006)
        self.assertAlmostEqual(np.sum(d**2 / np.diag(S)), 3.04, delta=0.005)
        P = np.linalg.inv(S)
        terms = [P[0, 0] * d[0] ** 2, 2 * P[0, 1] * d[0] * d[1], P[1, 1] * d[1] ** 2]
        np.testing.assert_allclose(terms, [3.64, 5.45, 3.55], atol=0.006)
        self.assertAlmostEqual(d @ P @ d, 12.64, delta=0.005)
        d = np.array([0.85, 1.6]) - mu
        self.assertAlmostEqual(d @ P @ d, 1.73, delta=0.005)

    def test_ratio(self):
        ratio = self.data[:, 0] / self.data[:, 1]
        self.assertAlmostEqual(ratio.mean(), 0.49, delta=0.005)
        self.assertAlmostEqual(ratio.std(), 0.07, delta=0.005)
        self.assertAlmostEqual(
            (0.85 / 1.2 - ratio.mean()) / ratio.std(), 3.3, delta=0.05
        )

    def test_limit(self):
        self.assertAlmostEqual(-2 * np.log(0.01), 9.21, delta=0.005)
        self.assertAlmostEqual(chi2.sf(9.21, 2), 0.01, delta=1e-4)


class Answers(unittest.TestCase):
    def test_correlated_pair(self):
        S = np.array([[1, 0.9], [0.9, 1]])
        for x, expected in ((np.array([1, 1]), 1.05), (np.array([1, -1]), 20)):
            self.assertAlmostEqual(x @ np.linalg.solve(S, x), expected, delta=0.005)

    def test_many_features(self):
        self.assertAlmostEqual(2 * norm.sf(3), 0.0027, delta=5e-5)
        self.assertAlmostEqual(1 - 0.9973**20, 0.053, delta=0.0005)
        self.assertEqual(100 * 101 // 2, 5050)


if __name__ == "__main__":
    unittest.main()
