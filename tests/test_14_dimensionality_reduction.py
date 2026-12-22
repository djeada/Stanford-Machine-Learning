"""Recomputes the numbers quoted in note 14."""

import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

SRC = Path(__file__).resolve().parents[1] / "src"
X = np.array([[5.0, 5.0], [4.0, 6.0], [1.0, 3.0], [2.0, 2.0]])


def principal(X, center=True):
    mu = X.mean(axis=0) * center
    S, U = np.linalg.eigh((X - mu).T @ (X - mu) / len(X))
    return mu, U[:, ::-1], S[::-1]


class ByHand(unittest.TestCase):
    def test_four_points(self):
        mu, U, S = principal(X)
        np.testing.assert_allclose(mu, [3, 4])
        np.testing.assert_allclose(S, [4.5, 0.5])
        np.testing.assert_allclose(np.abs(U[:, 0]), np.sqrt([0.5, 0.5]))
        z = (X - mu) @ np.array([1, 1]) / np.sqrt(2)
        np.testing.assert_allclose(z[[0, 1]], 2.12, atol=0.005)
        rebuilt = mu + z[:, None] * np.array([1, 1]) / np.sqrt(2)
        np.testing.assert_allclose(rebuilt[1], [4.5, 5.5])
        np.testing.assert_allclose(((X - rebuilt) ** 2).sum(axis=1), 0.5)

    def test_every_angle_adds_up(self):
        for t in np.linspace(0, np.pi, 13):
            u = np.array([np.cos(t), np.sin(t)])
            x = X - X.mean(axis=0)
            kept = np.mean((x @ u) ** 2)
            error = np.mean(((x - np.outer(x @ u, u)) ** 2).sum(axis=1))
            self.assertAlmostEqual(kept + error, 5)
            self.assertLessEqual(kept, 4.5 + 1e-12)

    def test_regression(self):
        self.assertAlmostEqual(np.polyfit(*X.T, 1)[0], 0.8)

    def test_units(self):
        _, U, S = principal(X * [10, 1])
        self.assertAlmostEqual(S[0] / S.sum(), 0.996, delta=0.0005)
        self.assertGreater(abs(U[0, 0]), 0.99)

    def test_useless_variance(self):
        _, U, S = principal(np.array([[8.0, 19], [8, 21], [12, 19], [12, 21]]))
        np.testing.assert_allclose(S, [4, 1])
        np.testing.assert_allclose(np.abs(U[:, 0]), [1, 0], atol=1e-12)

    def test_circle(self):
        t = np.arange(100) * 2 * np.pi / 100
        _, _, S = principal(np.column_stack([np.cos(t), np.sin(t)]))
        np.testing.assert_allclose(S, [0.5, 0.5])

    def test_without_centering(self):
        np.testing.assert_allclose(X.T @ X / 4, [[11.5, 14], [14, 18.5]])
        _, U, _ = principal(X, center=False)
        np.testing.assert_allclose(np.abs(U[:, 0]), [0.62, 0.79], atol=0.005)


class Pictures(unittest.TestCase):
    def test_faces(self):
        faces = loadmat(SRC / "exercise_7/data/faces.mat")["X"]
        self.assertEqual(faces.shape, (5000, 1024))
        _, _, S = principal(faces)
        share = np.cumsum(S) / S.sum()
        for k, value in ((1, 0.30), (16, 0.74), (100, 0.93)):
            self.assertAlmostEqual(share[k - 1], value, delta=0.005)
        needed = [int(np.searchsorted(share, q)) + 1 for q in (0.9, 0.95, 0.99)]
        self.assertEqual(needed, [68, 129, 332])
        stored = 5000 * 100 + 100 * 1024 + 1024
        self.assertEqual(stored, 603424)
        self.assertAlmostEqual(5000 * 1024 / stored, 8.5, delta=0.05)

    def test_digits(self):
        data = loadmat(SRC / "exercise_3/data/data.mat")
        a, b, ya, yb = train_test_split(
            data["X"],
            data["y"].ravel(),
            test_size=1000,
            stratify=data["y"],
            random_state=0,
        )
        share = np.cumsum(PCA().fit(a).explained_variance_ratio_)
        self.assertAlmostEqual(share[1], 0.19, delta=0.005)
        self.assertAlmostEqual(share[29], 0.80, delta=0.01)
        self.assertAlmostEqual(int(np.searchsorted(share, 0.99)) + 1, 153, delta=2)
        pca = PCA(30).fit(a)
        few = KNeighborsClassifier(3).fit(pca.transform(a), ya)
        few = few.score(pca.transform(b), yb)
        every = KNeighborsClassifier(3).fit(a, ya).score(b, yb)
        self.assertAlmostEqual(few, 0.95, delta=0.01)
        self.assertLess(abs(few - every), 0.015)
        logistic = LogisticRegression(max_iter=3000).fit(pca.transform(a), ya)
        self.assertLess(logistic.score(pca.transform(b), yb), few)


if __name__ == "__main__":
    unittest.main()
