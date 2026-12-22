"""Recomputes the numbers quoted in note 16 (about 15 seconds)."""

import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).resolve().parents[1] / "src/exercise_8/data"
no = np.nan
Y = np.array(
    [
        [5, 5, 0, 0, no],
        [5, no, no, 0, no],
        [no, 4, 0, no, no],
        [0, 0, 5, 4, no],
        [0, 0, 5, 0, no],
    ]
)


def half_step(F, rated, E, lam):
    I = lam * np.eye(F.shape[1])
    return np.array(
        [np.linalg.solve(F[r].T @ F[r] + I, F[r].T @ e[r]) for r, e in zip(rated, E)]
    )


def factorize(E, rated, k, lam, sweeps=20, seed=0):
    Theta = np.random.default_rng(seed).normal(0, 0.1, (E.shape[1], k))
    for _ in range(sweeps):
        X = half_step(Theta, rated, E, lam)
        Theta = half_step(X, rated.T, E.T, lam)
    return X, Theta


class SmallTable(unittest.TestCase):
    rated = ~np.isnan(Y)
    mu = np.nanmean(Y, axis=1, keepdims=True)

    def test_one_sided_problems(self):
        x, y = np.array([0.9, 1, 0.1, 0]), np.array([5, 5, 0, 0])
        theta = x @ y / (x @ x + 0.1)
        self.assertAlmostEqual(x @ x + 0.1, 1.92)
        self.assertAlmostEqual(theta, 4.95, delta=0.005)
        self.assertAlmostEqual(theta * 0.99, 4.90, delta=0.005)
        theta = np.array([5, 5, 0, 0])
        self.assertEqual(theta @ [5, 5, 0, 0] / (theta @ theta), 1)
        self.assertEqual(theta[[1, 2]] @ [4, 0] / (theta[[1, 2]] @ theta[[1, 2]]), 0.8)
        self.assertEqual(theta @ Y[3, :4], 0)

    def test_means(self):
        np.testing.assert_allclose(self.mu.ravel(), [2.5, 2.5, 2, 2.25, 1.25])
        self.assertEqual((4 + 0) / 5, 0.8)

    def test_gradients(self):
        rng = np.random.default_rng(1)
        X, Theta, lam = rng.normal(size=(5, 2)), rng.normal(size=(5, 2)), 0.3

        def J(X, Theta):
            E = np.where(self.rated, X @ Theta.T - np.nan_to_num(Y), 0)
            return (np.sum(E**2) + lam * (np.sum(X**2) + np.sum(Theta**2))) / 2

        E = np.where(self.rated, X @ Theta.T - np.nan_to_num(Y), 0)
        h = 1e-5
        for i, k in np.ndindex(5, 2):
            step = np.zeros((5, 2))
            step[i, k] = h
            slope = (J(X + step, Theta) - J(X - step, Theta)) / (2 * h)
            self.assertAlmostEqual(slope, (E @ Theta + lam * X)[i, k], places=6)
            slope = (J(X, Theta + step) - J(X, Theta - step)) / (2 * h)
            self.assertAlmostEqual(slope, (E.T @ X + lam * Theta)[i, k], places=6)

    def test_filled_table(self):
        E = np.where(self.rated, Y - self.mu, 0)
        for seed in range(3):
            X, Theta = factorize(E, self.rated, 2, 0.1, 400, seed)
            P = self.mu + X @ Theta.T
            np.testing.assert_allclose(P[:, 4], self.mu[:, 0])
            holes = [P[1, 1], P[1, 2], P[2, 0], P[2, 3]]
            np.testing.assert_allclose(holes, [4.9, 0.2, 3.9, 0.2], atol=0.06)

    def test_answers(self):
        self.assertAlmostEqual(2.5 + 2.5 / 1.1, 4.77, delta=0.005)
        self.assertAlmostEqual(2.5 + 2.5 / 11, 2.73, delta=0.005)
        self.assertEqual((1682 + 943) * 10, 26250)


class MovieLens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = loadmat(DATA / "movies.mat")
        cls.Y, cls.rated = data["Y"].astype(float), data["R"].astype(bool)
        lines = (DATA / "movie_ids.txt").read_text(encoding="latin-1").splitlines()
        cls.names = [line.split(" ", 1)[1].strip() for line in lines if line.strip()]
        cls.counts = cls.rated.sum(axis=1)
        cls.sums = np.where(cls.rated, cls.Y, 0).sum(axis=1)

    def means(self, mask, kappa=5):
        total = np.where(mask, self.Y, 0).sum(axis=1, keepdims=True)
        overall = self.Y[mask].mean()
        return (total + kappa * overall) / (mask.sum(axis=1, keepdims=True) + kappa)

    def test_the_table(self):
        self.assertEqual(self.rated.shape, (1682, 943))
        self.assertEqual(self.rated.sum(), 100000)
        self.assertAlmostEqual(self.rated.mean(), 0.063, delta=0.0005)
        self.assertEqual((self.Y[self.rated].min(), self.Y[self.rated].max()), (1, 5))

    def test_means_of_movies(self):
        self.assertEqual(np.sum(self.sums == 5 * self.counts), 10)
        self.assertEqual(np.sum(self.counts == 1), 141)
        santa = self.names.index("Santa with Muscles (1996)")
        self.assertEqual((self.counts[santa], self.sums[santa]), (2, 10))
        self.assertAlmostEqual(self.Y[self.rated].mean(), 3.53, delta=0.005)
        damped = self.means(self.rated)[:, 0]
        self.assertAlmostEqual(damped[santa], 3.95, delta=0.005)
        best = damped.argmax()
        self.assertEqual(self.names[best], "Schindler's List (1993)")
        self.assertEqual(self.counts[best], 298)
        self.assertAlmostEqual(damped[best], 4.45, delta=0.005)

    def test_errors(self):
        order = np.random.default_rng(0).permutation(np.flatnonzero(self.rated))
        masks = []
        for part in np.split(order, [80000, 90000]):
            mask = np.zeros(self.rated.shape, bool)
            mask.flat[part] = True
            masks.append(mask)
        train, val, test = masks

        def rmse(P, mask):
            return np.sqrt(np.mean((P - self.Y)[mask] ** 2))

        movie = self.means(train)
        user = np.where(train, self.Y - movie, 0).sum(axis=0) / (train.sum(axis=0) + 10)

        def learned(base, lam):
            X, Theta = factorize(self.Y - base, train, 10, lam)
            return base + X @ Theta.T

        flat = np.full(self.Y.shape, self.Y[train].mean())
        self.assertAlmostEqual(rmse(flat, test), 1.13, delta=0.005)
        movies = np.broadcast_to(movie, self.Y.shape)
        self.assertAlmostEqual(rmse(movies, test), 1.03, delta=0.005)
        self.assertAlmostEqual(rmse(movie + user, test), 0.94, delta=0.006)
        chosen = learned(movie, 10)
        self.assertAlmostEqual(rmse(chosen, test), 0.94, delta=0.008)
        self.assertAlmostEqual(rmse(learned(movie + user, 15), test), 0.91, delta=0.01)
        self.assertGreater(rmse(learned(movie, 2), val), rmse(movies, val) - 0.02)
        self.assertGreater(rmse(learned(movie, 3), val), rmse(chosen, val))
        self.assertGreater(rmse(learned(movie, 30), val), rmse(chosen, val))

    def test_neighbors_of_star_wars(self):
        X, _ = factorize(self.Y - self.means(self.rated), self.rated, 10, 10)
        often = np.flatnonzero(self.counts >= 50)
        distance = np.linalg.norm(
            X[often] - X[self.names.index("Star Wars (1977)")], axis=1
        )
        near = {self.names[i] for i in often[np.argsort(distance)[1:4]]}
        self.assertIn("Empire Strikes Back, The (1980)", near)
        self.assertIn("Return of the Jedi (1983)", near)
        self.assertIn("Raiders of the Lost Ark (1981)", near)


if __name__ == "__main__":
    unittest.main()
