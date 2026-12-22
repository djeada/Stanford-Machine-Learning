import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.naive_bayes import BernoulliNB

# Part 1: a spam filter small enough to check by hand.
emails = ["buy deal", "buy", "meeting", "meeting deal"]
spam = np.array([1, 1, 0, 0])
vectorizer = CountVectorizer(binary=True, vocabulary=["buy", "deal", "meeting"])
X = vectorizer.fit_transform(emails).toarray()
print("feature vectors:\n", X)

# Share of emails in each class that contain a word, with one imaginary email
# that has it and one that lacks it (Laplace smoothing).
word_given = np.array(
    [(X[spam == c].sum(0) + 1) / (sum(spam == c) + 2) for c in (0, 1)]
)
new = vectorizer.transform(["buy deal"]).toarray()[0]
# Present words count with p, absent words with 1 - p; both classes have prior 1/2.
joint = 0.5 * np.prod(np.where(new == 1, word_given, 1 - word_given), axis=1)
posterior = joint / joint.sum()
print(f"P(spam | 'buy deal') = {posterior[1]:.3f}")
np.testing.assert_allclose(posterior, [0.1, 0.9])
np.testing.assert_allclose(
    BernoulliNB().fit(X, spam).predict_proba([new])[0], posterior
)

# Part 2: ten validation emails, each with its label and its score.
label = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 1])
score = np.array([0.1, 0.4, 0.35, 0.8, 0.45, 0.05, 0.6, 0.9, 0.75, 0.85])
print("threshold  TP FP FN  precision  recall     F1")
for threshold in (0.35, 0.5, 0.8):
    flagged = score >= threshold
    tp = np.sum(flagged & (label == 1))
    fp = np.sum(flagged & (label == 0))
    fn = np.sum(~flagged & (label == 1))
    f1 = 2 * tp / (2 * tp + fp + fn)
    print(f"{threshold:9.2f}  {tp:2d} {fp:2d} {fn:2d}", end="")
    print(f"  {tp / (tp + fp):9.4f}  {tp / (tp + fn):6.4f} {f1:6.4f}")
    np.testing.assert_allclose(f1, f1_score(label, flagged))

# Only thresholds equal to a score can change the set of flagged emails.
best = max(np.unique(score), key=lambda t: f1_score(label, score >= t))
print("best threshold on these ten:", best)
assert best == 0.35
