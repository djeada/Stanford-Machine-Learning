"""Recomputes the numbers quoted in note 13."""

import math
import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.cluster import KMeans, kmeans_plusplus

DATA = Path(__file__).resolve().parents[1] / "src/exercise_7/data"


def k_means(X, mu):
    X, mu = np.asarray(X, float), np.asarray(mu, float)
    costs, rounds = [], 0
    while True:
        squares = ((X[:, None] - mu) ** 2).sum(axis=2)
        c = squares.argmin(axis=1)
        costs.append(squares.min(axis=1).mean())
        new = np.array(
            [
                X[c == k].mean(axis=0) if np.any(c == k) else mu[k]
                for k in range(len(mu))
            ]
        )
        costs.append(((X - new[c]) ** 2).sum(axis=1).mean())
        if np.allclose(new, mu, atol=1e-12):
            return c, mu, costs, rounds
        mu, rounds = new, rounds + 1


class ByHand(unittest.TestCase):
    def test_four_points(self):
        _c, mu, costs, rounds = k_means([[0], [2], [8], [10]], [[0], [2]])
        np.testing.assert_allclose(costs[:4], [25, 8.67, 4.22, 1], atol=0.005)
        np.testing.assert_allclose(mu.ravel(), [1, 9])
        self.assertEqual(rounds, 2)
        self.assertAlmostEqual(3 * (20 / 3 - 2) ** 2, 65.3, delta=0.05)
        self.assertAlmostEqual(costs[0] - costs[1], 16.3, delta=0.05)

    def test_rectangle(self):
        X = np.array([[0, 0], [0, 1], [4, 0], [4, 1]])
        good, bad = k_means(X, X[[0, 2]]), k_means(X, X[[0, 1]])
        np.testing.assert_allclose(good[1], [[0, 0.5], [4, 0.5]])
        np.testing.assert_allclose(bad[1], [[2, 0], [2, 1]])
        self.assertAlmostEqual(good[2][-1], 0.25)
        self.assertAlmostEqual(bad[2][-1], 4)

    def test_answers(self):
        def spread(*x):
            return np.sum((np.array(x) - np.mean(x)) ** 2)

        self.assertAlmostEqual(spread(0, 2, 8, 10), 68)
        self.assertAlmostEqual(spread(0, 2) + spread(8, 10, 100), 5525, delta=0.5)
        x = [0, 2, 8, 10, 100]
        cuts = [spread(*x[:i]) + spread(*x[i:]) for i in range(1, 5)]
        self.assertEqual(int(np.argmin(cuts)), 3)
        self.assertEqual(sum(abs(v - 0) for v in (0, 0, 9)), 9)
        self.assertEqual(sum(abs(v - 3) for v in (0, 0, 9)), 12)
        self.assertAlmostEqual(np.mean([8, 10, 100]), 39.3, delta=0.05)
        self.assertAlmostEqual(math.log(0.05) / math.log(0.995), 597.6, delta=0.05)


class ExerciseData(unittest.TestCase):
    X = loadmat(DATA / "data2.mat")["X"]

    def costs(self, K, plus=False, count=300):
        rng = np.random.default_rng(5)
        out = []
        for seed in range(count):
            start = (
                kmeans_plusplus(self.X, K, random_state=seed)[0]
                if plus
                else self.X[rng.choice(len(self.X), K, replace=False)]
            )
            out.append(k_means(self.X, start)[2][-1])
        return np.array(out)

    def test_figure_run(self):
        _, _, costs, rounds = k_means(self.X, [[3, 3], [6, 2], [8, 5]])
        self.assertEqual(rounds, 6)
        self.assertAlmostEqual(costs[-1], 0.89, delta=0.005)
        self.assertTrue(np.all(np.diff(costs) < 1e-12))

    def test_elbow(self):
        for K, J in zip(range(1, 6), (6.53, 3.04, 0.89, 0.70, 0.54)):
            model = KMeans(K, n_init=50, random_state=0).fit(self.X)
            self.assertAlmostEqual(model.inertia_ / 300, J, delta=0.006)

    def test_starts(self):
        plain = self.costs(3)
        self.assertAlmostEqual(np.mean(plain < 0.89), 0.87, delta=0.06)
        self.assertGreater(np.mean(self.costs(3, plus=True) < 0.89), 0.97)
        best = 0.2282
        plain, plus = self.costs(10), self.costs(10, plus=True)
        self.assertGreater(plain.min(), best - 1e-3)
        self.assertLess(np.mean(plain < best * 1.001), 0.06)
        self.assertAlmostEqual(np.mean(plus < best * 1.001), 0.06, delta=0.05)
        self.assertLess(np.median(plus), np.median(plain))

    def test_photo(self):
        A = loadmat(DATA / "bird_small.mat")["A"].reshape(-1, 3)
        self.assertEqual((len(A), len(np.unique(A, axis=0))), (16384, 13930))
        self.assertEqual((16384 * 24, 16384 * 4 + 16 * 24), (393216, 65920))
        model = KMeans(16, n_init=5, random_state=0).fit(A.astype(float))
        error = math.sqrt(model.inertia_ / A.size)
        self.assertAlmostEqual(error, 12.5, delta=0.2)


if __name__ == "__main__":
    unittest.main()
