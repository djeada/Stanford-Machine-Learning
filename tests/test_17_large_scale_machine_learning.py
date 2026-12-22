"""Recomputes the numbers quoted in note 17 (the simulations take some seconds)."""

import unittest

import numpy as np
from scipy.special import expit

x, y = np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 7.0])


class ByHand(unittest.TestCase):
    def test_memory(self):
        self.assertAlmostEqual(10**8 * 100 * 8 / 2**30, 75, delta=0.6)

    def test_batch_and_single_steps(self):
        terms = -y * x
        np.testing.assert_allclose(terms, [-2, -6, -21])
        self.assertAlmostEqual(terms.mean(), -9.67, delta=0.005)
        self.assertAlmostEqual(-0.1 * terms.mean(), 0.967, delta=0.0005)
        self.assertAlmostEqual(x @ y / (x @ x), 2.07, delta=0.005)
        theta, errors, path = 0.0, [], []
        for i in range(6):
            errors.append(theta * x[i % 3] - y[i % 3])
            theta -= 0.1 * errors[-1] * x[i % 3]
            path.append(theta)
        np.testing.assert_allclose(errors[:3], [-2, -2.6, -4.84])
        np.testing.assert_allclose(
            path, [0.2, 0.72, 2.172, 2.155, 1.893, 2.289], atol=6e-4
        )
        np.testing.assert_allclose(y / x, [2, 1.5, 2.33], atol=0.005)

    def test_map_reduce(self):
        x = np.linspace(-1, 1, 6)
        X = np.column_stack([np.ones(6), x])
        terms = -(1 + 2 * x)[:, None] * X
        a, b = terms[:2], terms[2:]
        np.testing.assert_allclose(a.sum(axis=0), [1.2, -1.12])
        np.testing.assert_allclose(b.sum(axis=0), [-7.2, -4.48])
        np.testing.assert_allclose(terms.sum(axis=0), [-6, -5.6])
        np.testing.assert_allclose(terms.mean(axis=0), [-1, -0.933], atol=0.0005)
        np.testing.assert_allclose(a.mean(axis=0), [0.6, -0.56])
        np.testing.assert_allclose(b.mean(axis=0), [-1.8, -1.12])
        np.testing.assert_allclose((a.mean(axis=0) + b.mean(axis=0)) / 2, [-0.6, -0.84])

    def test_answers(self):
        self.assertAlmostEqual(100 / (100 / 4 + 5), 3.3, delta=0.05)
        self.assertAlmostEqual(100 / (100 / 100 + 5), 16.7, delta=0.05)
        best = 29 / 14
        single = (best * x - y) * x
        np.testing.assert_allclose(single, [0.07, 2.29, -2.36], atol=0.005)
        self.assertAlmostEqual(single.sum(), 0)
        first = x[:2] @ y[:2] / (x[:2] @ x[:2])
        self.assertAlmostEqual(first, 1.6)
        self.assertAlmostEqual((first + 7 / 3) / 2, 1.97, delta=0.005)
        self.assertEqual(np.var([0, 2]), 1)
        self.assertEqual(np.var([4, 6]), 1)
        self.assertEqual(np.var([0, 2, 4, 6]), 5)
        self.assertEqual((4 + 52) / 4 - (12 / 4) ** 2, 5)


def descend(X, y, size, alpha, examples, seed=0):
    rng = np.random.default_rng(seed)
    theta, path = np.zeros(X.shape[1]), []
    order = rng.permutation(len(y))
    for step in range(examples // size):
        start = step * size % len(y)
        if start == 0:
            order = rng.permutation(len(y)) if size < len(y) else order
        rows = order[start : start + size]
        rate = alpha(step) if callable(alpha) else alpha
        theta = theta - rate * X[rows].T @ (expit(X[rows] @ theta) - y[rows]) / len(
            rows
        )
        path.append(theta)
    return path


class Simulated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        m = 100_000
        cls.X = np.column_stack([np.ones(m), rng.normal(size=(m, 20))])
        truth = np.r_[-1, rng.normal(0, 0.4, 20)]
        cls.y = (rng.random(m) < expit(cls.X @ truth)).astype(float)
        theta = np.zeros(21)
        for _ in range(12):
            h = expit(cls.X @ theta)
            H = (cls.X * (h * (1 - h))[:, None]).T @ cls.X
            theta = theta - np.linalg.solve(H, cls.X.T @ (h - cls.y))
        cls.best = 0
        cls.best = cls.excess(theta)

    @classmethod
    def excess(cls, theta):
        z = cls.X @ theta
        return np.mean(np.logaddexp(0, z) - cls.y * z) - cls.best

    def test_work(self):
        m = len(self.y)
        mini = descend(self.X, self.y, 100, 0.3, m // 10)
        self.assertLess(self.excess(mini[-1]), 0.0065)
        batch = descend(self.X, self.y, m, 4, 20 * m)
        self.assertGreater(self.excess(batch[3]), 0.005)
        self.assertLess(self.excess(batch[5]), 0.005)
        self.assertLess(self.excess(batch[-1]), 1e-4)

    def test_floor(self):
        def floor(alpha):
            path = descend(self.X, self.y, 1, alpha, 2 * len(self.y))
            return np.median([self.excess(t) for t in path[-50_000::1000]])

        large, small = floor(0.1), floor(0.003)
        shrinking = floor(lambda t: 200 / (t + 2000))
        self.assertAlmostEqual(large, 0.08, delta=0.012)
        self.assertTrue(30 < large / small < 60)
        self.assertLess(shrinking, small)

    def test_changing_tastes(self):
        rng = np.random.default_rng(5)
        m = 60_000
        X = np.column_stack([np.ones(m), rng.normal(size=(m, 2))])
        turn = np.clip((np.arange(m) - 20_000) / 20_000, 0, 1)
        z = -1 + 1.5 * (1 - turn) * X[:, 1] + 1.5 * turn * X[:, 2]
        y = (rng.random(m) < expit(z)).astype(float)

        def loss(rate):
            theta, h = np.zeros(3), np.empty(m)
            for t in range(m):
                h[t] = expit(X[t] @ theta)
                theta = theta - rate(t) * (h[t] - y[t]) * X[t]
            return -np.mean(np.log(np.where(y == 1, h, 1 - h))[40_000:])

        ideal = -np.mean(np.log(np.where(y == 1, expit(z), 1 - expit(z)))[40_000:])
        self.assertLess(loss(lambda t: 0.02), ideal + 0.01)
        self.assertGreater(loss(lambda t: 5 / (t + 50)), ideal + 0.08)
        self.assertGreater(loss(lambda t: 0.02 * (t < 10_000)), ideal + 0.3)


if __name__ == "__main__":
    unittest.main()
