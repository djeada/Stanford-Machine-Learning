"""Checks the solution of exercise 8 and the numbers quoted in its notebook."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SRC, DATA = ROOT / "src/exercise_8/src", ROOT / "src/exercise_8/data"


def load(name):
    """Every exercise has its own algorithms.py, so give each module a unique name."""
    unique = f"exercise_8_{name.replace('/', '_')}"
    spec = importlib.util.spec_from_file_location(unique, SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


algorithms, preprocessing = load("algorithms"), load("preprocessing")
script_algorithms = load("src/algorithms")  # the version behind src/src/ex8.py


def servers(name):
    return preprocessing.read_data(DATA / name, ("X", "Xval", "yval"))


def equal_steps(density):
    return np.linspace(density.min(), density.max(), 1000)


class Anomalies(unittest.TestCase):
    def test_f1(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            a, b = rng.random((2, 30)) < 0.4
            self.assertAlmostEqual(algorithms.compute_f1(a, b), f1_score(b, a))
        self.assertEqual(algorithms.compute_f1(np.zeros(4), np.ones(4)), 0)

    def test_two_features(self):
        x, x_val, y_val = servers("data1.mat")
        detector = algorithms.GaussianDetector.from_array(x)
        density = detector.density(x_val)
        epsilon, f1 = detector.select_threshold(x_val, y_val, equal_steps(density))
        self.assertAlmostEqual(epsilon / 8.99985e-05, 1, places=4)
        self.assertEqual(detector.is_anomaly(x).sum(), 6)
        self.assertAlmostEqual(f1, 0.875)
        epsilon, f1 = detector.select_threshold(x_val, y_val)
        self.assertAlmostEqual(epsilon / 4.99e-4, 1, delta=0.001)
        self.assertEqual(detector.is_anomaly(x).sum(), 6)
        self.assertAlmostEqual(f1, 0.875)

    def test_eleven_features(self):
        # The old search with 1000 equal steps found only F1 = 0.615.
        x, x_val, y_val = servers("data2.mat")
        detector = algorithms.GaussianDetector.from_array(x)
        epsilon, f1 = detector.select_threshold(x_val, y_val)
        self.assertAlmostEqual(f1, 0.75)
        self.assertAlmostEqual(epsilon / 6.41e-21, 1, delta=0.001)
        self.assertEqual(detector.is_anomaly(x).sum(), 10)
        flagged = detector.is_anomaly(x_val)
        self.assertEqual((flagged[y_val == 1].sum(), flagged[y_val == 0].sum()), (6, 0))

    def test_why_the_grid_fails(self):
        x, x_val, y_val = servers("data2.mat")
        detector = algorithms.GaussianDetector.from_array(x)
        density = detector.density(x_val)
        grid = equal_steps(density)
        epsilon, f1 = detector.select_threshold(x_val, y_val, grid)
        self.assertEqual(epsilon, grid[1])
        self.assertAlmostEqual(epsilon / 1.38e-18, 1, delta=0.002)
        self.assertAlmostEqual(f1, 0.615, places=3)
        self.assertEqual(detector.is_anomaly(x).sum(), 117)
        logarithmic = np.geomspace(density.min(), density.max(), 1000)
        self.assertAlmostEqual(
            detector.select_threshold(x_val, y_val, logarithmic)[1], 0.75
        )

    def test_one_hit_more_or_less(self):
        more, fewer = 2 * 7 / (2 * 7 + 3), 2 * 5 / (2 * 5 + 5)
        self.assertAlmostEqual(more - 0.75, 0.08, delta=0.01)
        self.assertAlmostEqual(0.75 - fewer, 0.08, delta=0.01)

    def test_script(self):
        x, x_val, y_val = servers("data2.mat")
        parameters = script_algorithms.get_gaussian_parameters(x)
        density = script_algorithms.compute_gauss(x_val, *parameters)
        self.assertAlmostEqual(
            script_algorithms.select_threshold(y_val, density)[0], 0.75
        )


class Ratings(unittest.TestCase):
    y, r = preprocessing.read_ratings(DATA / "movies.mat")

    def small(self):
        x, theta = preprocessing.read_data(DATA / "movieParams.mat", ("X", "Theta"))
        return x[:5, :3], theta[:4, :3], self.y[:5, :4], self.r[:5, :4]

    def test_mean_rating(self):
        # With R as the numbers 0 and 1 the old notebook printed 4.52.
        self.assertEqual((self.r.sum(), self.r[0].sum()), (100000, 452))
        self.assertAlmostEqual(self.y[0, self.r[0]].mean(), 3.88, delta=0.005)
        self.assertAlmostEqual(self.y[self.r].mean(), 3.53, delta=0.005)

    def test_titles(self):
        titles = preprocessing.read_text_file(DATA / "movie_ids.txt")
        titles = preprocessing.strip_ids(titles)
        self.assertEqual((len(titles), titles[0]), (1682, "Toy Story (1995)"))
        # The old reader left unprintable characters where there are accents.
        self.assertIn("Misérables, Les (1995)", titles)

    def test_reference_costs(self):
        for _lambda, cost in (0, 22.22), (1.5, 31.34):
            found = algorithms.collaborative_cost(*self.small(), _lambda)[0]
            self.assertAlmostEqual(found, cost, delta=0.006)

    def test_gradient_numerically(self):
        x, theta, y, r = self.small()
        start, h = np.r_[x.ravel(), theta.ravel()], 1e-5

        def cost(p):
            return algorithms.collaborative_cost(
                p[:15].reshape(5, 3), p[15:].reshape(4, 3), y, r, 1.5
            )[0]

        steps = h * np.eye(len(start))
        numeric = [(cost(start + e) - cost(start - e)) / (2 * h) for e in steps]
        _, x_grad, theta_grad = algorithms.collaborative_cost(x, theta, y, r, 1.5)
        found = np.r_[x_grad.ravel(), theta_grad.ravel()]
        np.testing.assert_allclose(found, numeric, atol=1e-6)
        # In src/src the penalty was wrong: lambda times the gradient, not the parameters.
        found = script_algorithms.collaborative_filtering_gradient(x, theta, y, r, 1.5)
        np.testing.assert_allclose(found, numeric, atol=1e-6)

    def test_any_size(self):
        # The old fit worked only for five movies, four users and three features.
        rng = np.random.default_rng(0)
        y = np.clip(rng.normal(size=(12, 2)) @ rng.normal(size=(2, 9)) + 3, 1, 5)
        r = rng.random(y.shape) < 0.8
        r[3], r[:, 5] = False, False
        model = algorithms.CollaborativeFiltering(num_features=2, _lambda=0.1)
        model.fit(y, r, rng)
        prediction = model.predict()
        self.assertEqual(prediction.shape, y.shape)
        self.assertLess(np.abs(prediction - y)[r].mean(), 0.2)
        # Without ratings a film gets the overall mean, and a user the means of the films.
        np.testing.assert_allclose(prediction[3], y[r].mean(), atol=1e-3)
        np.testing.assert_allclose(prediction[:, 5], model.mean, atol=1e-3)

    def test_top_predictions_ranks_movies(self):
        # The old version ranked the users for one movie and printed them as movies.
        model = algorithms.CollaborativeFiltering(num_features=1)
        model.x = np.array([[1.0], [3.0], [2.0], [0.0], [5.0]])
        model.theta = np.array([[-1.0], [1.0]])
        model.mean = np.zeros(5)
        ratings, movies = model.top_predictions(user=1, n=3)
        np.testing.assert_array_equal(movies, [4, 1, 2])
        np.testing.assert_array_equal(ratings, [5, 3, 2])
        allowed = np.array([True, True, True, True, False])
        self.assertEqual(model.top_predictions(1, 1, allowed)[1][0], 1)

    def test_held_out_ratings(self):
        films, users = np.nonzero(self.r)
        hidden = np.random.default_rng(0).permutation(len(films))[:10000]
        films, users = films[hidden], users[hidden]
        r_train = self.r.copy()
        r_train[films, users] = False
        truth = self.y[films, users]

        def rmse(prediction):
            return np.sqrt(np.mean((prediction - truth) ** 2))

        model = algorithms.CollaborativeFiltering(10, 10)
        model.fit(self.y, r_train, np.random.default_rng(0), max_iterations=100)
        self.assertAlmostEqual(rmse(self.y[r_train].mean()), 1.13, delta=0.006)
        self.assertAlmostEqual(rmse(model.mean[films]), 1.02, delta=0.006)
        self.assertAlmostEqual(rmse(model.predict()[films, users]), 0.93, delta=0.015)


if __name__ == "__main__":
    unittest.main()
