"""Recompute the numbers quoted in the note on logistic regression."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slides/resources"))
figures = importlib.import_module("06_logistic_regression")
cost, newton, ones = figures.cost, figures.newton, figures.ones


def close(actual, expected, digits):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.51 * 10.0**-digits)


class SmallNumbers(unittest.TestCase):
    def test_line_is_moved_by_large_tumours_and_the_sigmoid_is_not(self):
        size = np.array([1, 1.5, 2, 2.5, 3, 3.8, 3.4, 4, 4.5, 5, 5.5, 6, 14, 15, 16])
        y = np.repeat([0.0, 1.0], [6, 9])
        for n, line_cut in [(12, 3.52), (15, 4.17)]:
            slope, intercept = np.polyfit(size[:n], y[:n], 1)
            close((0.5 - intercept) / slope, line_cut, 2)
            theta = newton(ones(size[:n]), y[:n])
            close(-theta[0] / theta[1], 3.56, 2)
        close(intercept + slope * 16, 1.22, 2)

    def test_sigmoid_odds_and_losses(self):
        close(expit([2, -2, -1]), [0.881, 0.119, 0.269], 3)
        close(np.exp(0.206), 1.23, 2)
        close(-np.log([0.5, 0.01]), [0.69, 4.61], 2)
        close(np.log(0.8 / 0.2), 1.386, 3)
        self.assertEqual(expit(38.0), 1.0)

    def test_confident_mistake(self):
        h = expit(5.0)
        close([h, h * h * (1 - h)], [0.9933, 0.0066], 4)
        close(1 / (h * (1 - h)), 150, -1)


class FourStudents(unittest.TestCase):
    X = ones(np.array([-2.0, -1, 1, 2]))
    y = np.array([0.0, 1, 0, 1])

    def gradient(self, theta):
        return self.X.T @ (expit(self.X @ theta) - self.y) / 4

    def test_first_step(self):
        close(cost(np.zeros(2), self.X, self.y), 0.6931, 4)
        np.testing.assert_allclose(self.gradient(np.zeros(2)), [0, -0.25])
        step = np.array([0, 0.25])
        close(cost(step, self.X, self.y), 0.6500, 4)
        close(self.gradient(step), [0, -0.0965], 4)

    def test_minimum(self):
        theta = newton(self.X, self.y)
        close(theta, [0, 0.4196], 4)
        close(cost(theta, self.X, self.y), 0.6420, 4)
        close(expit(self.X @ theta), [0.302, 0.397, 0.603, 0.698], 3)

    def test_separable_outcomes_have_no_minimum(self):
        costs = [
            cost(np.array([0, s]), self.X, np.array([0, 0, 1, 1])) for s in (1, 5, 10)
        ]
        close(costs[0], 0.220, 3)
        close(costs[1], 0.0034, 4)
        close(costs[2], 0.00002, 5)


class Applicants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = np.loadtxt(ROOT / "src/exercise_2/data/data1.txt", delimiter=",")
        cls.scores, cls.X, cls.y = data[:, :2], ones(data[:, :2]), data[:, 2]
        cls.theta = newton(cls.X, cls.y)

    def test_fit(self):
        close(self.theta[0], -25.161, 3)
        close(self.theta[1:], [0.2062, 0.2015], 4)
        close(cost(self.theta, self.X, self.y), 0.2035, 4)
        close(expit(self.theta @ [1, 45, 85]), 0.776, 3)
        close(expit(self.theta @ [1, 60, 60]), 0.332, 3)
        close((np.log(9) - self.theta @ [1, 60, 0]) / self.theta[2], 74.4, 1)
        self.assertEqual(np.sum((self.X @ self.theta >= 0) == self.y), 89)
        close(cost(10 * self.theta, self.X, self.y), 1.03, 2)

    def test_thresholds(self):
        h = expit(self.X @ self.theta)
        for threshold, alarms, misses in [(0.2, 8, 0), (0.5, 6, 5), (0.8, 3, 11)]:
            self.assertEqual(np.sum((h >= threshold) & (self.y == 0)), alarms)
            self.assertEqual(np.sum((h < threshold) & (self.y == 1)), misses)

    def descend(self, X, alpha, steps):
        theta = np.zeros(3)
        for _ in range(steps):
            theta -= alpha * X.T @ (expit(X @ theta) - self.y) / len(self.y)
        return cost(theta, X, self.y)

    def test_gradient_descent_needs_scaling(self):
        close(self.descend(self.X, 0.001, 10000), 0.585, 3)
        scaled = ones((self.scores - self.scores.mean(0)) / self.scores.std(0))
        close(self.descend(scaled, 1.0, 400), 0.2036, 4)


class Iris(unittest.TestCase):
    def test_one_vs_all(self):
        iris = load_iris()
        X, kind = ones(iris.data[:, 2:]), iris.target
        scores = np.array([X @ newton(X, (kind == k) * 1.0, 1.0) for k in range(3)])
        self.assertEqual(np.sum((scores[1] >= 0) == (kind == 1)), 90)
        self.assertEqual(np.sum(scores.argmax(0) == kind), 145)


if __name__ == "__main__":
    unittest.main()
