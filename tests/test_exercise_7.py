"""Checks the solution of exercise 7 and the numbers quoted in its notebook."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans as ReferenceKMeans
from sklearn.decomposition import PCA as ReferencePca

ROOT = Path(__file__).resolve().parents[1]
SRC, DATA = ROOT / "src/exercise_7/src", ROOT / "src/exercise_7/data"


def load(name):
    """Every exercise has its own algorithms.py, so give each module a unique name."""
    spec = importlib.util.spec_from_file_location(
        f"exercise_7_{name}", SRC / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


algorithms, preprocessing = load("algorithms"), load("preprocessing")


class Clusters(unittest.TestCase):
    x = preprocessing.read_data(DATA / "data2.mat")[0]
    start = np.array([[3, 3], [6, 2], [8, 5]])

    def test_course_example(self):
        model = algorithms.KMeans(3)
        model.fit(self.x, initial_centroids=self.start)
        history = model.centroids_history
        first = [[2.428, 3.158], [5.814, 2.634], [7.119, 3.617]]
        np.testing.assert_allclose(history[1], first, atol=0.0006)
        final = [[1.954, 5.026], [3.044, 1.015], [6.034, 3.001]]
        np.testing.assert_allclose(model.centroids, final, atol=0.0006)
        self.assertEqual(len(history), 7)
        costs = [4.087, 3.548, 3.332, 2.877, 1.549, 0.898, 0.889]
        np.testing.assert_allclose(model.distortion_history, costs, atol=0.0006)
        distances2 = np.sum((self.x[:3, np.newaxis] - self.start) ** 2, axis=2)
        np.testing.assert_array_equal(distances2.argmin(axis=1) + 1, [1, 3, 2])

    def test_same_as_scikit_learn(self):
        reference = ReferenceKMeans(3, init=self.start.astype(float), n_init=1).fit(
            self.x
        )
        model = algorithms.KMeans(3)
        model.fit(self.x, initial_centroids=self.start)
        np.testing.assert_allclose(
            model.centroids, reference.cluster_centers_, atol=1e-8
        )
        self.assertAlmostEqual(model.distortion * len(self.x), reference.inertia_)

    def test_centroid_without_points(self):
        # The old code took the mean of no points and went on with NaN.
        model = algorithms.KMeans(3)
        model.fit(self.x, initial_centroids=np.array([[3, 3], [6, 2], [100, 100]]))
        self.assertTrue(np.isfinite(model.centroids).all())
        np.testing.assert_array_equal(model.centroids[2], [100, 100])

    def test_start_has_different_points(self):
        x = np.repeat([[0.0, 0], [1, 1], [5, 5]], [500, 1, 1], axis=0)
        for seed in range(5):
            model = algorithms.KMeans(3)
            model.fit(x, rng=np.random.default_rng(seed))
            self.assertEqual(model.distortion, 0)
        with self.assertRaises(ValueError):
            algorithms.KMeans(4).fit(x)

    def test_some_starts_are_bad(self):
        model = algorithms.KMeans(3)
        finals = model.fit_best_of(self.x, 100, np.random.default_rng(3))
        self.assertAlmostEqual(model.distortion, 0.889, delta=0.0006)
        self.assertTrue(75 < np.sum(finals < 0.9) < 99)
        self.assertGreater(finals.max(), 2.8)

    def test_elbow(self):
        for k, expected in (1, 6.53), (2, 3.04), (3, 0.89), (4, 0.70):
            model = algorithms.KMeans(k)
            model.fit_best_of(self.x, 20, np.random.default_rng(0))
            self.assertAlmostEqual(model.distortion, expected, delta=0.015)


class Colours(unittest.TestCase):
    def test_colours_are_rounded(self):
        # 0.4999 * 255 = 127.47 and 0.999 * 255 = 254.7. The old code cut off the decimals.
        points = np.array([[0.4999, 0.999, 0.0], [0.4999, 0.999, 0.0]])
        model = algorithms.KMeans(1)
        model.fit(points, initial_centroids=points[:1])
        image = algorithms.reconstruct_image(model, points, (1, 2, 3))
        np.testing.assert_array_equal(np.asarray(image)[0, 0], [127, 255, 0])

    def test_bird(self):
        (pixels,) = preprocessing.read_data(DATA / "bird_small.mat", ("A",))
        points = preprocessing.pixels_to_points(pixels)
        self.assertEqual(points.shape, (16384, 3))
        self.assertEqual(len(np.unique(points, axis=0)), 13930)
        model = algorithms.KMeans(16)
        model.fit(points, 15, rng=np.random.default_rng(1))
        self.assertLess(model.distortion, 0.0095)
        image = np.asarray(algorithms.reconstruct_image(model, points, pixels.shape))
        self.assertEqual(image.shape, pixels.shape)
        self.assertEqual(len(np.unique(image.reshape(-1, 3), axis=0)), 16)
        self.assertAlmostEqual(
            128 * 128 * 24 / (16 * 24 + 128 * 128 * 4), 6.0, delta=0.05
        )


class Components(unittest.TestCase):
    x = preprocessing.read_data(DATA / "data1.mat")[0]

    def test_course_example(self):
        scaled = preprocessing.FeatureNormalizer(self.x).normalize(self.x)
        model = algorithms.Pca(1)
        model.fit(scaled)
        np.testing.assert_allclose(np.abs(model.u[:, 0]), [0.7071, 0.7071], atol=1e-4)
        z = model.project(scaled)
        recovered = model.recover(z)
        self.assertAlmostEqual(abs(z[0, 0]), 1.496, places=3)
        np.testing.assert_allclose(recovered[0], [-1.058, -1.058], atol=0.0006)
        # The course divides by the sample deviation.
        factor = np.sqrt(49 / 50)
        self.assertAlmostEqual(abs(factor * z[0, 0]), 1.481, places=3)
        self.assertAlmostEqual(factor * recovered[0, 0], -1.047, places=3)
        self.assertAlmostEqual(model.retained_variance()[0], 0.868, places=3)

    def test_mean_is_subtracted(self):
        # The old code relied on centred data. On the raw data its first direction
        # pointed from the origin to the mean, (0.63, 0.78) in place of (0.77, 0.64).
        model = algorithms.Pca(1)
        model.fit(self.x)
        reference = ReferencePca(1).fit(self.x)
        np.testing.assert_allclose(
            np.abs(model.u[:, 0]), np.abs(reference.components_[0])
        )
        np.testing.assert_allclose(np.abs(model.u[:, 0]), [0.769, 0.639], atol=0.0006)
        by_reference = reference.inverse_transform(reference.transform(self.x))
        np.testing.assert_allclose(model.recover(model.project(self.x)), by_reference)

    def test_faces(self):
        (faces,) = preprocessing.read_data(DATA / "faces.mat")
        model = algorithms.Pca(100)
        model.fit(faces)
        shares = model.retained_variance()
        np.testing.assert_allclose(
            shares[[0, 9, 99]], [0.303, 0.674, 0.933], atol=0.0006
        )
        needed = [int(np.argmax(shares >= goal)) + 1 for goal in (0.90, 0.95, 0.99)]
        self.assertEqual(needed, [68, 129, 332])
        lost = np.sum((faces - model.recover(model.project(faces))) ** 2)
        self.assertAlmostEqual(
            lost / np.sum((faces - faces.mean(axis=0)) ** 2), 1 - shares[99]
        )


if __name__ == "__main__":
    unittest.main()
