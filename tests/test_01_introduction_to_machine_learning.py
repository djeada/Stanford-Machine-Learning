"""Recompute the numbers quoted in the introduction to machine learning."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("01_introduction_to_machine_learning")


class SmallExample(unittest.TestCase):
    def test_line_and_baseline(self):
        size, price = np.array([1, 1.5, 2, 2.5]), np.array([200, 260, 350, 390])
        slope, start = np.polyfit(size, price, 1)
        np.testing.assert_allclose([start, slope], [69, 132])
        guess = start + slope * np.array([1.2, 2.2])
        np.testing.assert_allclose(guess, [227.4, 359.4])
        errors = abs(guess - [215, 370])
        np.testing.assert_allclose([*errors, errors.mean()], [12.4, 10.6, 11.5])
        self.assertEqual(price.mean(), 300)
        self.assertEqual(abs(300 - np.array([215, 370])).mean(), 77.5)
        self.assertEqual(77.5 - 11.5, 66)

    def test_error_measures(self):
        for errors, absolute, squared in ((2, 8), 5, 34), ((5, 5), 5, 25):
            self.assertEqual(np.mean(errors), absolute)
            self.assertEqual(np.mean(np.square(errors)), squared)


class Houses(unittest.TestCase):
    def setUp(self):
        self.size, self.price = figures.houses()

    def test_line_and_parabola(self):
        self.assertEqual(len(self.size), 47)
        self.assertEqual(self.size.min(), 0.852)
        line, parabola = (np.polyfit(self.size, self.price, d) for d in (1, 2))
        self.assertAlmostEqual(np.polyval(line, 0.75), 172, delta=0.5)
        self.assertAlmostEqual(np.polyval(parabola, 0.75), 170, delta=0.5)
        self.assertAlmostEqual(np.polyval(line, 0.01), 73, delta=0.5)

    def test_random_splits(self):
        line, mean = figures.split_errors(self.size, self.price).T
        self.assertAlmostEqual(line.mean(), 54, delta=1)
        self.assertAlmostEqual(mean.mean(), 99.5, delta=1)
        low, high = np.percentile(line, [5, 95])
        self.assertGreater(high / low, 1.6)


class Tumours(unittest.TestCase):
    def setUp(self):
        self.x, self.malignant = figures.nuclei()

    def test_counts(self):
        self.assertEqual((len(self.x), self.malignant.sum()), (569, 212))
        between = (self.x[:, 0] >= 14) & (self.x[:, 0] < 16)
        self.assertEqual((between.sum(), self.malignant[between].sum()), (91, 45))
        self.assertAlmostEqual(1 - self.malignant.mean(), 0.63, delta=0.005)

    def test_classifiers(self):
        for features, share in (1, 0.88), (2, 0.89):
            x = self.x[:, :features]
            model = make_pipeline(StandardScaler(), LogisticRegression()).fit(
                x, self.malignant
            )
            self.assertAlmostEqual(model.score(x, self.malignant), share, delta=0.006)

    def test_clusters(self):
        model = make_pipeline(StandardScaler(), KMeans(2, n_init=20, random_state=0))
        agree = np.mean(model.fit_predict(self.x) == self.malignant)
        self.assertAlmostEqual(max(agree, 1 - agree), 0.86, delta=0.01)


class CocktailParty(unittest.TestCase):
    def test_only_ica_separates(self):
        _, sources, mixtures = figures.mixed_signals()
        np.testing.assert_allclose(mixtures[:, 0], sources.sum(1))
        np.testing.assert_allclose(mixtures[:, 1], sources @ [0.5, 2])
        svd, ica = figures.separate(mixtures)
        np.testing.assert_allclose(np.corrcoef(svd.T), np.eye(2), atol=1e-10)
        self.assertLess(figures.match(sources, svd).max(), 0.95)
        self.assertGreater(figures.match(sources, ica).max(axis=1).min(), 0.99)

    def test_svd_returns_the_recordings(self):
        _, _, mixtures = figures.mixed_signals()
        u, s, vt = np.linalg.svd(mixtures, full_matrices=False)
        np.testing.assert_allclose(u * s @ vt, mixtures, atol=1e-10)

    def test_third_microphone(self):
        _, _, mixtures = figures.mixed_signals()
        rng = np.random.default_rng(1)
        three = np.c_[mixtures, mixtures @ [0.3, -0.8]] + 0.01 * rng.normal(
            size=(2000, 3)
        )
        s = np.linalg.svd(three - three.mean(0), compute_uv=False)
        self.assertGreater(s[1] / s[2], 20)


if __name__ == "__main__":
    unittest.main()
