"""Recomputes the numbers quoted in note 18.

The OCR system is trained twice, which takes about two minutes. Its results
depend a little on the library versions, so the tolerances are wide.
"""

import contextlib
import importlib.util
import io
import runpy
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
spec = importlib.util.spec_from_file_location(
    "photo_ocr", ROOT / "slides/resources/18_photo_ocr.py"
)
ocr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ocr)


def positions(H, W, h, w, s):
    return ((H - h) // s + 1) * ((W - w) // s + 1)


class ByHand(unittest.TestCase):
    def test_windows(self):
        self.assertEqual(ocr.SHAPE + (ocr.WIN,), (96, 240, 28))
        self.assertEqual((96 - 28) // 4 + 1, 18)
        self.assertEqual((240 - 28) // 4 + 1, 54)
        self.assertEqual(positions(96, 240, 28, 28, 4), 972)
        self.assertEqual(positions(96, 240, 28, 28, 1), 14697)
        self.assertEqual(positions(600, 800, 82, 36, 8), 6240)

    def test_products(self):
        self.assertAlmostEqual(0.90 * 0.95 * 0.98, 0.838, delta=0.0005)
        self.assertAlmostEqual(0.98**10, 0.82, delta=0.005)
        self.assertLess(1000 * 10 / 3600, 3)

    def test_edit_distance(self):
        self.assertEqual(ocr.edit_distance("GATE", "GTE"), 1)
        self.assertEqual(ocr.edit_distance("CAT", "CUTS"), 2)
        self.assertEqual(ocr.edit_distance("GATE", ""), 4)
        self.assertEqual(ocr.edit_distance("", "A"), 1)

    def test_overlap(self):
        a, b = np.zeros((4, 6), bool), np.zeros((4, 6), bool)
        a[:, :4] = b[:, 2:] = True
        self.assertEqual(((a & b).sum(), (a | b).sum()), (8, 24))

    def test_single_digits(self):
        d = load_digits()
        a, b, ya, yb = train_test_split(
            d.data, d.target, test_size=0.4, random_state=0, stratify=d.target
        )
        p = KNeighborsClassifier(3).fit(a, ya).score(b, yb)
        self.assertAlmostEqual(p, 0.986, delta=0.005)

    def test_house_numbers(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = runpy.run_path(str(ROOT / "examples/18_ocr.py"))
        self.assertAlmostEqual(result["by_hand"] / 1000, 0.95, delta=0.025)
        self.assertAlmostEqual(result["whole"] / 1000, 0.87, delta=0.03)


class WholeSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings("ignore", module="sklearn")
        cls.small, cls.large = ocr.train(0, 2500), ocr.train(1, 10_000)
        rng = np.random.default_rng(100)
        cls.photos = [ocr.photo(rng) for _ in range(300)]

    def test_ceiling_analysis(self):
        words, letters = ocr.ceiling(self.small, self.photos)
        np.testing.assert_allclose(words, [0.63, 0.70, 0.88, 1], atol=0.08)
        gains = np.diff(words)
        self.assertEqual(int(np.argmin(gains)), 0)  # detection matters least
        self.assertAlmostEqual(letters[0], 0.14, delta=0.05)

    def test_more_data(self):
        words, letters = ocr.ceiling(self.large, self.photos)
        self.assertAlmostEqual(words[0], 0.85, delta=0.06)
        self.assertAlmostEqual(letters[0], 0.05, delta=0.03)
        share = []
        for i in range(3):
            mixed = [self.large[j] if j == i else self.small[j] for j in range(3)]
            share.append(ocr.ceiling(mixed, self.photos)[0][0])
        np.testing.assert_allclose(share, [0.65, 0.67, 0.74], atol=0.08)
        self.assertGreater(words[0], max(share))

    def test_artificial_copies(self):
        results = ocr.synthesis((1, 64))
        noise, distorted = results[ocr.noisy_copy], results[ocr.distorted_copy]
        np.testing.assert_allclose(noise, 0.58, atol=0.05)
        self.assertAlmostEqual(distorted[0], 0.56, delta=0.06)
        self.assertAlmostEqual(distorted[1], 0.83, delta=0.05)


if __name__ == "__main__":
    unittest.main()
