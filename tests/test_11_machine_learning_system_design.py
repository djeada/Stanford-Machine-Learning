"""Recomputes the numbers quoted in note 11."""

import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB

DATA = Path(__file__).resolve().parents[1] / "src/exercise_6/data"


def logistic(X, y):
    with warnings.catch_warnings():  # scikit-learn 1.10 renames C to alpha = 1/C
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(C=0.1, max_iter=2000).fit(X, y)


def counts(p, y, threshold):
    flagged = p >= threshold
    return tuple(
        int(np.sum(a & b))
        for a, b in ((flagged, y == 1), (flagged, y == 0), (~flagged, y == 1))
    )


class SpamFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mat, last = loadmat(DATA / "spamTrain.mat"), loadmat(DATA / "spamTest.mat")
        X, y = mat["X"].astype(float), mat["y"][:, 0].astype(int)
        cls.X, cls.y, cls.X_cv, cls.y_cv = X[:3000], y[:3000], X[3000:], y[3000:]
        cls.X_test, cls.y_test = (
            last["Xtest"].astype(float),
            last["ytest"][:, 0].astype(int),
        )
        lines = (DATA / "vocab.txt").read_text().splitlines()
        cls.words = [line.split()[1] for line in lines if line.strip()]
        cls.model = logistic(cls.X, cls.y)
        cls.p = cls.model.predict_proba(cls.X_cv)[:, 1]
        cls.bayes = BernoulliNB().fit(cls.X, cls.y)
        cls.p_bayes = cls.bayes.predict_proba(cls.X_cv)[:, 1]

    def test_vocabulary(self):
        self.assertEqual(len(self.words), 1899)
        self.assertNotIn("viagra", self.words)
        for word in (
            "guarante",
            "monei",
            "httpaddr",
            "dollarnumb",
            "emailaddr",
            "number",
        ):
            self.assertIn(word, self.words)

    def test_word_shares(self):
        def share(word):
            column = self.X[:, self.words.index(word)]
            return column[self.y == 1].mean(), column[self.y == 0].mean()

        spam, ham = share("click")
        self.assertGreater(spam, 0.5)
        self.assertAlmostEqual(1 / ham, 18, delta=0.5)
        spam, ham = share("wrote")
        self.assertLess(spam, 0.01)
        self.assertAlmostEqual(ham, 1 / 3, delta=0.01)
        spam, ham = share("now")
        self.assertTrue(ham < spam < 1.4 * ham)
        spam, ham = share("httpaddr")
        self.assertLess(spam, ham)

    def test_share_of_spam(self):
        for y in (self.y, self.y_cv, self.y_test):
            self.assertTrue(0.3 < y.mean() < 1 / 3)
        self.assertEqual(int(self.y_cv.sum()), 313)

    def test_mistakes(self):
        self.assertEqual(np.sum((self.p_bayes >= 0.5) != self.y_cv), 51)
        self.assertEqual(counts(self.p, self.y_cv, 0.5), (296, 5, 17))
        self.assertAlmostEqual(296 / 301, 0.983, delta=0.0005)
        self.assertAlmostEqual(296 / 313, 0.946, delta=0.0005)
        self.assertAlmostEqual(592 / 614, 0.964, delta=0.0005)
        self.assertAlmostEqual(
            100 * (1 - self.model.score(self.X, self.y)), 0.6, delta=0.05
        )
        self.assertAlmostEqual(np.sqrt(1000 * 0.022 * 0.978), 4.6, delta=0.05)

    def test_bayes_curves_have_met(self):
        train = 1 - self.bayes.score(self.X, self.y)
        self.assertTrue(0.04 < train < 0.051)

    def test_removing_placeholders(self):
        missed = (self.p < 0.5) & (self.y_cv == 1)
        has_url = self.X_cv[:, self.words.index("httpaddr")] == 1
        self.assertEqual(np.sum(missed & has_url), 13)
        gone = {"httpaddr", "emailaddr", "number", "dollarnumb"}
        keep = [i for i, word in enumerate(self.words) if word not in gone]
        new = logistic(self.X[:, keep], self.y).predict(self.X_cv[:, keep]) != self.y_cv
        old = (self.p >= 0.5) != self.y_cv
        self.assertEqual(
            (new.sum(), np.sum(old & ~new), np.sum(new & ~old)), (23, 5, 6)
        )

    def test_threshold(self):
        def f1(t):
            tp, fp, fn = counts(self.p, self.y_cv, t)
            return 2 * tp / (2 * tp + fp + fn)

        best = max(np.unique(self.p), key=f1)
        self.assertAlmostEqual(f1(best), 0.976, delta=0.0005)
        self.assertAlmostEqual(best, 0.38, delta=0.01)
        p_test = self.model.predict_proba(self.X_test)[:, 1]
        self.assertEqual(counts(p_test, self.y_test, 0.38), (305, 7, 3))
        self.assertAlmostEqual(610 / 620, 0.984, delta=0.0005)
        self.assertEqual(int(np.sum(self.y_test == 0)), 692)

    def test_costs(self):
        def cost(t):
            _, fp, fn = counts(self.p, self.y_cv, t)
            return 9 * fp + fn

        self.assertEqual(cost(0.9), 91)
        self.assertEqual(cost(0.708956), 29)
        self.assertEqual(min(cost(t) for t in np.unique(self.p)), 29)

    def test_rarer_spam(self):
        recall, alarm = 296 / 313, 5 / 687
        self.assertAlmostEqual(100 * alarm, 0.73, delta=0.005)
        self.assertAlmostEqual(9900 * alarm, 72, delta=0.5)
        self.assertAlmostEqual(
            100 * recall / (100 * recall + 9900 * alarm), 0.57, delta=0.005
        )

    def test_calibration(self):
        group = (self.p >= 0.7) & (self.p < 0.9)
        self.assertEqual((group.sum(), self.y_cv[group].sum()), (62, 62))
        low, high = self.p_bayes < 0.01, self.p_bayes > 0.99
        self.assertEqual(np.sum(low | high), 958)
        self.assertEqual(
            np.sum(low & (self.y_cv == 1)) + np.sum(high & (self.y_cv == 0)), 36
        )
        self.assertAlmostEqual(np.mean((self.p - self.y_cv) ** 2), 0.018, delta=0.0005)
        self.assertAlmostEqual(
            np.mean((self.p_bayes - self.y_cv) ** 2), 0.047, delta=0.0005
        )

    def test_copies(self):
        seen = {row.tobytes() for row in self.X}
        copy = np.array([row.tobytes() in seen for row in self.X_cv])
        wrong = (self.p >= 0.5) != self.y_cv
        self.assertEqual((copy.sum(), np.sum(wrong & copy)), (117, 0))
        self.assertAlmostEqual(100 * wrong[~copy].mean(), 2.5, delta=0.05)


class ByHand(unittest.TestCase):
    def test_table_of_words(self):
        emails = [
            "Buy now at a great discount",
            "Meeting Andrew now",
            "Deal of the century",
        ]
        words = ["buy", "discount", "deal", "andrew", "now"]
        table = (
            CountVectorizer(binary=True, vocabulary=words)
            .fit_transform(emails)
            .toarray()
        )
        np.testing.assert_array_equal(
            table, [[1, 1, 0, 0, 1], [0, 0, 0, 1, 1], [0, 0, 1, 0, 0]]
        )

    def test_naive_bayes(self):
        X, y = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]]), [1, 1, 0, 0]
        spam, ham = 0.5 * 3 / 4 * 1 / 2 * 3 / 4, 0.5 * 1 / 4 * 1 / 2 * 1 / 4
        self.assertEqual((spam, ham), (0.140625, 0.015625))
        for prior, answer in ((0.5, 0.9), (0.1, 0.5)):
            model = BernoulliNB(class_prior=[1 - prior, prior]).fit(X, y)
            self.assertAlmostEqual(model.predict_proba([[1, 1, 0]])[0, 1], answer)

    def test_brier(self):
        def expected(p, q=0.6):
            return q * (1 - p) ** 2 + (1 - q) * p**2

        self.assertAlmostEqual(expected(0.9), 0.33)
        self.assertAlmostEqual(expected(0.6), 0.24)
        self.assertAlmostEqual(0.49**2, 0.2401)
        np.testing.assert_allclose(-np.log([0.51, 0.99]), [0.673, 0.010], atol=0.0005)

    def test_answers(self):
        self.assertAlmostEqual(90 / 189, 0.476, delta=0.0005)
        self.assertAlmostEqual(180 / 289, 0.623, delta=0.0005)
        P, R = np.array([0.5, 0.7, 0.02]), np.array([0.4, 0.1, 1])
        np.testing.assert_allclose((P + R) / 2, [0.45, 0.40, 0.51])
        np.testing.assert_allclose(
            2 * P * R / (P + R), [0.444, 0.175, 0.039], atol=0.0005
        )


if __name__ == "__main__":
    unittest.main()
