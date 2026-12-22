"""Checks the solution of exercise 5 and the numbers quoted in its notebook."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/exercise_5/src"


def load(name):
    """Every exercise has its own algorithms.py, so give each module a unique name."""
    spec = importlib.util.spec_from_file_location(
        f"exercise_5_{name}", SRC / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


algorithms, preprocessing = load("algorithms"), load("preprocessing")
names = ("X", "y", "Xval", "yval", "Xtest", "ytest")
x, y, x_val, y_val, x_test, y_test = preprocessing.read_data(
    SRC.parent / "data/data.mat", names
)
x, x_val, x_test = preprocessing.include_intercept((x, x_val, x_test))
LAMBDAS = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]


def polynomial(_lambda, p=8):
    model = algorithms.PolynomialRegression(p, _lambda)
    model.fit(x, y)
    return model


class CostAndGradient(unittest.TestCase):
    def test_reference_values(self):
        model = algorithms.LinearRegression(1)
        model.theta = np.array([1.0, 1.0])
        self.assertAlmostEqual(model.compute_cost(x, y), 303.993, places=3)
        gradient = model.compute_cost_gradient(x, y)
        # The old code returned a 2 x 2 matrix here.
        self.assertEqual(gradient.shape, (2,))
        np.testing.assert_allclose(gradient, [-15.303, 598.251], atol=0.001)

    def test_gradient_numerically(self):
        model = polynomial(1)
        theta = np.random.default_rng(0).normal(size=9)

        def cost(t):
            model.theta = t
            return model.compute_cost(x, y)

        h = 1e-5
        numeric = [
            (cost(theta + h * e) - cost(theta - h * e)) / (2 * h) for e in np.eye(9)
        ]
        model.theta = theta
        np.testing.assert_allclose(
            model.compute_cost_gradient(x, y), numeric, rtol=1e-6
        )

    def test_gradient_leaves_theta_alone(self):
        model = algorithms.LinearRegression(1)
        model.theta = np.array([1.0, 2.0])
        model.compute_cost_gradient(x, y)
        np.testing.assert_array_equal(model.theta, [1, 2])


class Fit(unittest.TestCase):
    def test_line(self):
        model = algorithms.LinearRegression()
        model.fit(x, y)
        np.testing.assert_allclose(model.theta, [13.0879, 0.3678], atol=6e-5)
        found = [model.error(*s) for s in ((x, y), (x_val, y_val), (x_test, y_test))]
        np.testing.assert_allclose(found, [22.37, 29.43, 32.51], atol=0.006)

    def test_same_as_ridge(self):
        for _lambda in (0.01, 1, 100):
            model = polynomial(_lambda)
            powers = x[:, 1:] ** np.arange(1, 9)
            mean, std = powers.mean(axis=0), powers.std(axis=0)
            ridge = Ridge(alpha=_lambda).fit((powers - mean) / std, y)
            other = ridge.predict((x_val[:, 1:] ** np.arange(1, 9) - mean) / std)
            np.testing.assert_allclose(model.predict(x_val), other, rtol=1e-6)

    def test_minimum_is_exact(self):
        # The old minimizer stopped early and gave a validation error of 54.09.
        for _lambda in (0, 1, 3):
            gradient = polynomial(_lambda).compute_cost_gradient(x, y)
            np.testing.assert_allclose(gradient, 0, atol=1e-10)
        self.assertAlmostEqual(polynomial(0).error(x_val, y_val), 53.88, delta=0.02)

    def test_printed_polynomial_belongs_to_x(self):
        # The old text showed the parameters of the scaled powers as factors of x, x^2, ...
        model = polynomial(1, p=3)
        text = str(model).removeprefix("y = ").replace("- ", "+ -").split(" + ")
        factors = [float(term.split("x")[0]) for term in text]
        values = np.polynomial.polynomial.polyval(x_val[:, 1], factors)
        np.testing.assert_allclose(values, model.predict(x_val), atol=0.3)

    def test_one_example(self):
        # The old scaling divided by 1e-100 and predicted values around 1e105.
        model = algorithms.PolynomialRegression(8, 1)
        model.fit(x[:1], y[:1])
        np.testing.assert_allclose(model.predict(x_val), y[0])


class Curves(unittest.TestCase):
    def test_errors_have_no_penalty(self):
        # With the penalty left in, the old curve had its minimum at 0.3.
        train, validation = algorithms.validation_curve(8, LAMBDAS, x, y, x_val, y_val)
        table = [53.88, 9.36, 15.92, 17.15, 13.22, 7.93, 4.76, 4.26, 3.83, 8.89]
        np.testing.assert_allclose(validation, table, atol=0.02)
        table = [0.03, 0.11, 0.17, 0.22, 0.28, 0.44, 0.87, 1.96, 4.53, 14.83]
        np.testing.assert_allclose(train, table, atol=0.006)
        self.assertEqual(LAMBDAS[int(np.argmin(validation))], 3)

    def test_learning_curve_of_the_line(self):
        model = algorithms.LinearRegression()
        train, validation = algorithms.learning_curve(model, x, y, x_val, y_val)
        self.assertIsNone(model.theta)
        np.testing.assert_allclose(train[:4], [0, 0, 3.29, 2.84], atol=0.006)
        np.testing.assert_allclose(
            validation[[0, 1, 2]], [205.12, 110.30, 45.01], atol=0.006
        )
        self.assertTrue(np.all(np.abs(train[5:] - 21) < 4))
        self.assertTrue(np.all(validation[4:] < 36))

    def test_strong_penalty(self):
        model = polynomial(100)
        self.assertAlmostEqual(model.error(x, y), 56.73, delta=0.006)
        self.assertAlmostEqual(model.error(x_val, y_val), 56.29, delta=0.006)

    def test_test_set(self):
        self.assertAlmostEqual(polynomial(3).error(x_test, y_test), 3.57, delta=0.006)
        self.assertAlmostEqual(polynomial(1).error(x_test, y_test), 2.78, delta=0.006)

    def test_reference_with_the_sample_deviation(self):
        # Dividing by m - 1 makes the features smaller by sqrt(11/12), which is the
        # same as raising lambda from 3 to 3 * 12/11.
        self.assertAlmostEqual(
            polynomial(3 * 12 / 11).error(x_test, y_test), 3.8599, places=3
        )
        self.assertAlmostEqual(np.sqrt(12 / 11) - 1, 0.04, delta=0.005)


if __name__ == "__main__":
    unittest.main()
