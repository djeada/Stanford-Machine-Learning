"""Checks the solution of exercise 6 and the numbers quoted in its notebook."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SRC, DATA = ROOT / "src/exercise_6/src", ROOT / "src/exercise_6/data"


def load(name):
    """Every exercise has its own algorithms.py, so give each module a unique name."""
    spec = importlib.util.spec_from_file_location(
        f"exercise_6_{name}", SRC / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


algorithms, preprocessing = load("algorithms"), load("preprocessing")
VOCABULARY = [
    line.split("\t")[1] for line in (DATA / "vocab.txt").read_text().splitlines()
]
VALUES = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]


def fitted(model, x, y):
    model.fit(x, y)
    return model


class Boundaries(unittest.TestCase):
    def test_streets(self):
        x, y = preprocessing.read_data(DATA / "data1.mat")
        for c, width, wrong in (0.1, 1.58, 1), (1, 0.78, 1), (100, 0.14, 0):
            model = fitted(algorithms.LinearSvm(c), x, y)
            self.assertAlmostEqual(model.street_width, width, delta=0.006)
            self.assertAlmostEqual(model.error(x, y) * len(y), wrong)
            np.testing.assert_allclose(
                x @ model.theta[1:] + model.theta[0], model.score(x)
            )

    def test_kernel(self):
        value = algorithms.gaussian_kernel([1, 2, 1], [0, 4, -1], 2).item()
        self.assertAlmostEqual(value, 0.324652, places=6)

    def test_kernel_and_gamma_agree(self):
        x, y = preprocessing.read_data(DATA / "data2.mat")
        model = fitted(algorithms.GaussianSvm(1, 0.1), x, y)
        by_hand = SVC(
            C=1, kernel=lambda a, b: algorithms.gaussian_kernel(a, b, 0.1)
        ).fit(x, y)
        np.testing.assert_allclose(
            model.score(x), by_hand.decision_function(x), atol=1e-6
        )
        self.assertAlmostEqual(model.error(x, y) * len(y), 9, delta=1)
        self.assertAlmostEqual(
            fitted(algorithms.GaussianSvm(1, 1), x, y).error(x, y), 0.24, delta=0.005
        )


class Search(unittest.TestCase):
    x, y, x_val, y_val = preprocessing.read_data(
        DATA / "data3.mat", ("X", "y", "Xval", "yval")
    )

    def test_uses_the_validation_set(self):
        # The old search judged the pairs on a random fifth of the training set. It
        # ignored the validation set, and its choice changed from run to run.
        data = (self.x, self.y, self.x_val, self.y_val)
        best, errors = algorithms.search_c_and_sigma(*data, VALUES, VALUES)
        self.assertEqual((best.c, best.sigma), (1, 0.1))
        self.assertAlmostEqual(errors.min(), 0.035)
        self.assertEqual(np.sum(np.isclose(errors, 0.035)), 3)
        self.assertAlmostEqual(best.error(self.x, self.y), 0.052, delta=0.0005)
        again = algorithms.search_c_and_sigma(*data, VALUES, VALUES)[1]
        np.testing.assert_array_equal(errors, again)

    def test_hopeless_pairs(self):
        self.assertLess(self.y_val.mean(), 0.5)
        self.assertGreater(self.y.mean(), 0.5)
        self.assertAlmostEqual(1 - self.y_val.mean(), 0.565)

    def test_narrow_and_wide(self):
        for sigma, train, validation in (0.03, 0.5, 9.5), (1, 9.5, 7.5):
            model = fitted(algorithms.GaussianSvm(1, sigma), self.x, self.y)
            self.assertAlmostEqual(100 * model.error(self.x, self.y), train, delta=0.5)
            self.assertAlmostEqual(
                100 * model.error(self.x_val, self.y_val), validation, delta=0.5
            )


class Emails(unittest.TestCase):
    # Figure 11 of the exercise, counted from 1.
    EXPECTED = (
        86, 916, 794, 1077, 883, 370, 1699, 790, 1822, 1831, 883, 431, 1171, 794, 1002, 1893,
        1364, 592, 1676, 238, 162, 89, 688, 945, 1663, 1120, 1062, 1699, 375, 1162, 479, 1893,
        1510, 799, 1182, 1237, 810, 1895, 1440, 1547, 181, 1699, 1758, 1896, 688, 1676, 992,
        961, 1477, 71, 530, 1699, 531,
    )  # fmt: skip

    @staticmethod
    def tokens(text):
        cleaned = preprocessing.WordCleaner().clean(text)
        return preprocessing.Tokenizer(VOCABULARY).tokenize(cleaned)

    def test_sample_email(self):
        # The old tokenizer had no stemmer and accepted any vocabulary word that was
        # contained in the word, for example "ab" in "about". It found 37 features.
        tokens = self.tokens((DATA / "emailSample1.txt").read_text())
        self.assertEqual(tuple(t + 1 for t in tokens), self.EXPECTED)
        features = preprocessing.extract_features(tokens, len(VOCABULARY))
        self.assertEqual((len(features), features.sum()), (1899, 45))

    def test_address_is_in_the_vocabulary(self):
        # The old replacement "contentaddr" is not a word of the vocabulary.
        self.assertIn(
            VOCABULARY.index("emailaddr"), self.tokens("write to someone@example.com")
        )

    def test_stems(self):
        examples = {
            "caresses": "caress", "ponies": "poni", "agreed": "agre", "plastered": "plaster",
            "hopping": "hop", "filing": "file", "falling": "fall", "sized": "size",
            "happy": "happi", "sky": "sky", "relational": "relat", "electriciti": "electr",
            "hopefulness": "hope", "adoption": "adopt", "probate": "probat", "rate": "rate",
            "controll": "control", "discounting": "discount", "included": "includ",
            "is": "is", "sing": "sing", "feed": "feed",
        }  # fmt: skip
        stem = preprocessing.PorterStemmer().stem
        self.assertEqual({word: stem(word) for word in examples}, examples)

    def test_empty_email(self):
        self.assertEqual(preprocessing.extract_features(self.tokens(""), 1899).sum(), 0)


class SpamFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = preprocessing.read_data(DATA / "spamTrain.mat")
        cls.model = fitted(algorithms.LinearSvm(0.1), cls.x, cls.y)

    def test_accuracy(self):
        x_test, y_test = preprocessing.read_data(
            DATA / "spamTest.mat", ("Xtest", "ytest")
        )
        self.assertAlmostEqual(self.model.error(self.x, self.y), 0.00175, delta=0.0006)
        self.assertAlmostEqual(self.model.error(x_test, y_test), 0.011, delta=0.0011)
        blocked = np.sum(self.model.predict(x_test)[y_test == 0])
        self.assertAlmostEqual(blocked, 8, delta=1)
        self.assertAlmostEqual(y_test.mean(), 0.308)

    def test_words(self):
        order = np.argsort(self.model.theta[1:])
        top = {VOCABULARY[j] for j in order[-10:]}
        bottom = {VOCABULARY[j] for j in order[:10]}
        self.assertLessEqual({"click", "remov", "guarante", "our", "price"}, top)
        self.assertLessEqual({"spamassassin", "wrote", "rpm", "list"}, bottom)

    def test_sample_emails(self):
        expected = {"emailSample1": -0.81, "emailSample2": -3.68, "spamSample1": 1.60}
        for name, score in (expected | {"spamSample2": 0.80}).items():
            tokens = Emails.tokens((DATA / f"{name}.txt").read_text())
            features = preprocessing.extract_features(tokens, 1899)
            self.assertAlmostEqual(self.model.score(features).item(), score, delta=0.02)


if __name__ == "__main__":
    unittest.main()
