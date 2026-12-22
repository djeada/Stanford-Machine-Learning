"""Recomputes the numbers quoted in note 10."""

import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
data = loadmat(ROOT / "src/exercise_5/data/data.mat")
train, cv, test = (
    (data[a][:, 0], data[b][:, 0])
    for a, b in (("X", "y"), ("Xval", "yval"), ("Xtest", "ytest"))
)


def fit(x, y, degree, lam=0.0):
    powers = np.arange(1, degree + 1)
    raw = x[:, None] ** powers
    mean, std = raw.mean(axis=0), raw.std(axis=0)

    def design(q):
        return np.column_stack([np.ones(len(q)), (q[:, None] ** powers - mean) / std])

    # Ridge as a least-squares problem with extra rows; the intercept is free.
    extra = np.sqrt(lam) * np.eye(degree + 1)[1:]
    A = np.vstack([design(x), extra])
    theta = np.linalg.lstsq(A, np.r_[y, np.zeros(degree)], rcond=None)[0]
    return lambda q: design(q) @ theta


def J(h, xy):
    return np.mean((h(xy[0]) - xy[1]) ** 2) / 2


class DamData(unittest.TestCase):
    def test_sizes_and_baseline(self):
        self.assertEqual([len(s[0]) for s in (train, cv, test)], [12, 21, 21])
        mean = train[1].mean()
        self.assertAlmostEqual(J(lambda q: mean, cv), 82.25, delta=0.006)
        self.assertTrue(40**8 < 1e13 < np.abs(train[0]).max() ** 8 < 1e14)

    def test_three_models(self):
        for degree, lam, a, b in (
            (1, 0, 22.37, 29.43),
            (8, 0, 0.03, 53.88),
            (8, 3, 4.53, 3.83),
        ):
            h = fit(*train, degree, lam)
            self.assertAlmostEqual(J(h, train), a, delta=0.006)
            self.assertAlmostEqual(J(h, cv), b, delta=0.02)

    def test_last_point_dominates_degree_8(self):
        h = fit(*train, 8)
        squares = (h(cv[0]) - cv[1]) ** 2
        self.assertEqual(np.argmax(squares), np.argmax(cv[0]))
        self.assertGreater(squares.max(), squares.sum() / 2)

    def test_degree(self):
        errors = [J(fit(*train, d), cv) for d in range(1, 10)]
        self.assertEqual(int(np.argmin(errors)), 2)
        self.assertAlmostEqual(min(errors), 5.77, delta=0.006)

    def test_lambda_table(self):
        table = {
            0.01: (0.22, 17.15),
            0.1: (0.44, 7.93),
            1: (1.96, 4.26),
            3: (4.53, 3.83),
            10: (14.83, 8.89),
            100: (56.73, 56.29),
        }
        for lam, (a, b) in table.items():
            h = fit(*train, 8, lam)
            self.assertAlmostEqual(J(h, train), a, delta=0.006)
            self.assertAlmostEqual(J(h, cv), b, delta=0.006)
        self.assertAlmostEqual(J(fit(*train, 8, 3), test), 3.57, delta=0.006)
        self.assertAlmostEqual(J(fit(*train, 1), test), 32.51, delta=0.006)

    def test_choice_of_lambda_is_noisy(self):
        x, y = np.r_[train[0], cv[0]], np.r_[train[1], cv[1]]
        grid = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
        rng = np.random.default_rng(1)
        chosen = []
        for _ in range(500):
            p = rng.permutation(33)
            a, b = (x[p[:12]], y[p[:12]]), (x[p[12:]], y[p[12:]])
            chosen.append(grid[int(np.argmin([J(fit(*a, 8, lam), b) for lam in grid]))])
        self.assertLess(chosen.count(3), 100)
        self.assertGreater(sum(chosen.count(v) for v in (0.1, 0.3, 1)), 250)
        self.assertLessEqual(min(chosen), 0.01)
        self.assertGreaterEqual(max(chosen), 10)

    def test_learning_curves(self):
        x, y = np.r_[train[0], cv[0]], np.r_[train[1], cv[1]]

        def medians(degree, lam, m):
            rng = np.random.default_rng(2)
            out = []
            for _ in range(300):
                p = rng.permutation(33)
                used, held = p[11 : 11 + m], p[:11]
                h = fit(x[used], y[used], degree, lam)
                out.append((J(h, (x[used], y[used])), J(h, (x[held], y[held]))))
            return np.median(out, axis=0)

        a, b = medians(1, 0, 22)
        self.assertLess(abs(a - b), 5)
        self.assertGreater(a, 20)
        (a5, b5), (a22, b22) = medians(8, 0.01, 6), medians(8, 0.01, 22)
        self.assertLess(a5, a22)
        self.assertLess(a22, b22)
        self.assertLess(b22, b5 / 2)


class ByHand(unittest.TestCase):
    x = np.arange(-2.0, 3.0)

    def test_line_through_parabola(self):
        slope, height = np.polyfit(self.x, self.x**2, 1)
        np.testing.assert_allclose([slope, height], [0, 2], atol=1e-12)
        self.assertAlmostEqual(np.mean((self.x**2 - 2) ** 2) / 2, 1.4)
        q = np.array([-1.5, -0.5, 0.5, 1.5])
        self.assertAlmostEqual(np.mean((q**2 - 2) ** 2) / 2, 6.25 / 8)

    def test_bias_and_variance_at_zero(self):
        def variance(degree, x):
            A = np.vander(x, degree + 1)
            row = np.vander([0.0], degree + 1)
            return (row @ np.linalg.inv(A.T @ A) @ row.T).item()

        self.assertAlmostEqual(1 + 4 + variance(1, self.x), 5.2)
        self.assertAlmostEqual(1 + 4 + variance(1, np.repeat(self.x, 10)), 5.02)
        self.assertAlmostEqual(variance(2, self.x), 17 / 35)
        self.assertAlmostEqual(1 + variance(2, self.x), 1.49, delta=0.005)
        self.assertAlmostEqual(100 + 4 + 100 * variance(1, self.x), 124)
        self.assertAlmostEqual(100 + 100 * variance(2, self.x), 148.6, delta=0.05)

    def test_best_of_100_coins(self):
        below = binom.cdf(np.arange(21), 21, 0.5) ** 100
        best = 21 - below.sum()
        self.assertAlmostEqual(best, 16.1, delta=0.05)
        self.assertAlmostEqual(best / 21, 0.77, delta=0.005)


if __name__ == "__main__":
    unittest.main()
