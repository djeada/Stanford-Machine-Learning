"""Recompute the numbers quoted in the note on network representation."""

import importlib
import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.special import expit, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slides/resources"))
figures = importlib.import_module("08_neural_networks_representation")
CORNERS, layer = figures.CORNERS, figures.layer


def close(actual, expected, digits):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.51 * 10.0**-digits)


class Logic(unittest.TestCase):
    def test_single_unit(self):
        close(layer(CORNERS, figures.THETA1[:1])[:, 0], [0, 0, 0, 1], 4)
        soft = layer(CORNERS, np.array([[-8.3, 5.5, 5.5]]))[:, 0]
        close(soft, [0.0002, 0.057, 0.057, 0.937], 3)
        close(8.3 / 5.5, 1.51, 2)

    def test_xnor(self):
        hidden = layer(CORNERS, figures.THETA1)
        close(hidden[:, 0], [0, 0.000045, 0.000045, 0.999955], 6)
        close(hidden[:, 1], [0.999955, 0.000045, 0.000045, 0], 6)
        out = layer(hidden, figures.THETA2)[:, 0]
        close(out, [0.999955, 0.000045, 0.000045, 0.999955], 6)
        close(-10 + 20 * hidden[0].sum(), 9.9991, 4)

    def test_xor(self):
        hidden = layer(CORNERS, figures.THETA1)
        out = layer(hidden, -figures.THETA2)[:, 0]
        np.testing.assert_array_equal(out > 0.5, [0, 1, 1, 0])
        or_and = layer(CORNERS, np.array([[-10.0, 20, 20], [-30, 20, 20]]))
        out = layer(or_and, np.array([[-10.0, 20, -40]]))[:, 0]
        np.testing.assert_array_equal(out > 0.5, [0, 1, 1, 0])


class Counts(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(math.comb(2501, 2), 3126250)
        self.assertAlmostEqual(math.comb(7501, 2) / 1e6, 28, delta=0.5)
        self.assertEqual(7500 * 100 + 100, 750100)
        self.assertEqual(16 * (3 * 3 * 3 + 1), 448)
        self.assertAlmostEqual(math.factorial(25) / 1e25, 1.6, delta=0.05)
        sizes = [3, 5, 5, 4]
        shapes = [(b, a + 1) for a, b in itertools.pairwise(sizes)]
        self.assertEqual([a * b for a, b in shapes], [20, 30, 24])

    def test_softmax(self):
        z = np.array([1.0, 2, 3])
        close(softmax(z), [0.090, 0.245, 0.665], 3)
        close(expit(z), [0.731, 0.881, 0.953], 3)


class Digits(unittest.TestCase):
    def test_supplied_network(self):
        folder = figures.ROOT / "src/exercise_3/data"
        data, weights = loadmat(folder / "data.mat"), loadmat(folder / "weights.mat")
        label = data["y"].ravel().astype(int) % 10  # the file calls zero "10"
        self.assertEqual(weights["Theta1"].size + weights["Theta2"].size, 10285)
        out = layer(layer(data["X"], weights["Theta1"]), weights["Theta2"])
        out = np.roll(out, 1, axis=1)
        close(np.mean(out.argmax(1) == label), 0.975, 3)
        close(out[2500, [5, 3]], [0.908, 0.303], 3)
        close(out[2500].sum(), 1.23, 2)
        self.assertEqual((label[2500], label[844], out[844].argmax()), (5, 1, 8))
        self.assertLess(out[844].max(), 0.18)


if __name__ == "__main__":
    unittest.main()
