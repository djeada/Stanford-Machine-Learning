"""Recompute the numbers quoted in the note on backpropagation (about half a minute)."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("09_neural_networks_learning")
cost_gradient, ones, unpack = figures.cost_gradient, figures.ones, figures.unpack


def close(actual, expected, digits):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.51 * 10.0**-digits)


class HandNetwork(unittest.TestCase):
    problem = (figures.HAND_X, figures.HAND_Y, 0, 2)

    def test_forward(self):
        Theta1, Theta2 = unpack(figures.HAND, 2, 2)
        z2 = Theta1 @ [1, 1, 2]
        np.testing.assert_allclose(z2, [-1, 1])
        a2 = expit(z2)
        close(a2, [0.2689, 0.7311], 4)
        close(a2 * (1 - a2), 0.1966, 4)
        z3 = Theta2[0] @ np.r_[1, a2]
        close([z3, expit(z3)], [-0.1932, 0.4519], 4)

    def test_backward_and_step(self):
        J, gradient = cost_gradient(figures.HAND, *self.problem)
        close(J, 0.7944, 4)
        close(gradient[:6], [-0.2155, -0.2155, -0.4311, 0.1078, 0.1078, 0.2155], 4)
        close(gradient[6:], [-0.5481, -0.1474, -0.4007], 4)
        after = cost_gradient(figures.HAND - gradient, *self.problem)[0]
        close([after, np.exp(-after)], [0.215, 0.806], 3)

    def test_one_finite_difference(self):
        shift = 1e-4 * np.eye(9)[1]
        up = cost_gradient(figures.HAND + shift, *self.problem)[0]
        down = cost_gradient(figures.HAND - shift, *self.problem)[0]
        close([up, down], [0.7943709, 0.7944140], 7)
        close((up - down) / 2e-4, -0.2155, 4)

    def test_gradient_check(self):
        eps = 1e-5
        numerical = np.array(
            [
                cost_gradient(figures.HAND + eps * u, *self.problem)[0]
                - cost_gradient(figures.HAND - eps * u, *self.problem)[0]
                for u in np.eye(9)
            ]
        ) / (2 * eps)
        for mistake in (False, True):
            exact = cost_gradient(figures.HAND, *self.problem, mistake)[1]
            size = np.linalg.norm(exact) + np.linalg.norm(numerical)
            difference = np.linalg.norm(exact - numerical) / size
            if mistake:
                close(difference, 0.07, 2)
            else:
                self.assertLess(difference, 1e-9)

    def test_questions(self):
        h = expit(-0.1931757)
        close((h - 1) * h * (1 - h), -0.1358, 4)
        gradient = cost_gradient(figures.HAND, figures.HAND_X, figures.HAND_Y, 1, 2)[1]
        close(gradient[[6, 7, 3]], [-0.5481, 1.8526, 0.1078], 4)
        start = figures.HAND * np.r_[np.ones(6), np.zeros(3)]
        gradient = cost_gradient(start, *self.problem)[1]
        np.testing.assert_array_equal(gradient[:6], 0)
        self.assertTrue(np.all(gradient[6:] != 0))
        self.assertTrue(np.any(cost_gradient(start - gradient, *self.problem)[1][:6]))

    def test_constants(self):
        close(10 * np.log(2), 6.93, 2)
        close(np.sqrt(6 / (400 + 25)), 0.12, 2)
        self.assertEqual(2 * (25 * 401 + 10 * 26), 20570)


class Xor(unittest.TestCase):
    X = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0.0], [1], [1], [0]])

    def runs(self, hidden):
        for seed in range(200):
            start = np.random.default_rng(seed).normal(size=4 * hidden + 1)
            args = (self.X, self.Y, 0.004, hidden)
            run = minimize(cost_gradient, start, args=args, jac=True, method="BFGS")
            Theta1, Theta2 = unpack(run.x, hidden, 2)
            z = ones(expit(ones(self.X) @ Theta1.T)) @ Theta2.T
            yield run.fun, np.array_equal(z > 0, self.Y > 0.5)

    def test_two_units_sometimes_get_stuck(self):
        costs = np.array([cost for cost, _ in self.runs(2)])
        self.assertAlmostEqual(costs.min(), 0.156, delta=0.001)
        good = np.abs(costs - 0.156) < 0.002
        self.assertAlmostEqual(good.mean(), 0.68, delta=0.06)
        stuck = np.abs(costs - 0.446) < 0.002
        self.assertGreater(stuck.sum(), 0.6 * (~good).sum())

    def test_three_units_always_solve_it(self):
        self.assertTrue(all(solved for _, solved in self.runs(3)))


class Digits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = loadmat(figures.ROOT / "src/exercise_4/data/data.mat")
        cls.X, cls.label = data["X"], data["y"].ravel().astype(int) % 10
        cls.Y = np.eye(10)[cls.label]
        rng = np.random.default_rng(0)
        order = rng.permutation(5000)
        cls.train, cls.test = order[:4000], order[4000:]
        cls.start = rng.uniform(-0.12, 0.12, 10285)

    def accuracy(self, v, rows):
        Theta1, Theta2 = unpack(v, 25, 400)
        scores = ones(expit(ones(self.X[rows]) @ Theta1.T)) @ Theta2.T
        return np.mean(scores.argmax(1) == self.label[rows])

    def test_training(self):
        X, Y = self.X[self.train], self.Y[self.train]
        for lam, train, test in [(0, 1.0, 0.89), (1, 0.995, 0.93)]:
            run = minimize(
                cost_gradient,
                self.start,
                args=(X, Y, lam, 25),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 200},
            )
            self.assertAlmostEqual(self.accuracy(run.x, self.train), train, delta=0.005)
            self.assertAlmostEqual(self.accuracy(run.x, self.test), test, delta=0.02)

    def test_wrong_gradient_and_equal_weights(self):
        X, Y = self.X[self.train], self.Y[self.train]
        for start, mistake, low, high in [
            (self.start, False, 0.88, 0.92),
            (self.start, True, 0.80, 0.87),
            (np.full(10285, 0.1), False, 0.0, 0.6),
        ]:
            v = start
            for _ in range(400):
                v = v - cost_gradient(v, X, Y, 1, 25, mistake)[1]
            self.assertTrue(low < self.accuracy(v, self.test) < high)

    def test_logistic_regressions(self):
        X = self.X[self.train]
        scores = [
            LogisticRegression(C=1, max_iter=2000)
            .fit(X, self.label[self.train] == digit)
            .decision_function(self.X)
            for digit in range(10)
        ]
        right = np.argmax(scores, axis=0) == self.label
        self.assertAlmostEqual(right[self.train].mean(), 0.95, delta=0.01)
        self.assertAlmostEqual(right[self.test].mean(), 0.90, delta=0.01)


if __name__ == "__main__":
    unittest.main()
