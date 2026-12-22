"""Figures for note 11: a spam filter on the 5000 emails of exercise 6."""

import sys
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style

DATA = ROOT / "src/exercise_6/data"
mat = loadmat(DATA / "spamTrain.mat")
X, y = mat["X"].astype(float), mat["y"][:, 0].astype(int)
X_cv, y_cv, X, y = X[3000:], y[3000:], X[:3000], y[:3000]
words = [
    line.split()[1]
    for line in (DATA / "vocab.txt").read_text().splitlines()
    if line.strip()
]


def logistic():
    return LogisticRegression(C=0.1, max_iter=2000)


def draw_words():
    chosen = [
        "click",
        "remov",
        "guarante",
        "monei",
        "free",
        "our",
        "now",
        "httpaddr",
        "linux",
        "url",
        "wrote",
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for row, word in enumerate(reversed(chosen)):
        column = X[:, words.index(word)]
        ham, spam = 100 * column[y == 0].mean(), 100 * column[y == 1].mean()
        ax.plot([ham, spam], [row, row], color=C.light, lw=3, zorder=1)
        ax.plot(ham, row, "o", color=C.blue, label="legitimate" if row == 0 else None)
        ax.plot(spam, row, "o", color=C.orange, label="spam" if row == 0 else None)
    ax.set_yticks(range(len(chosen)), reversed(chosen))
    ax.set(
        xlabel="percent of emails that contain the word",
        title="What the words give away",
    )
    ax.legend(loc="center right")
    save(fig, __file__, "11_words.svg")


def draw_learning_curves():
    sizes = [50, 100, 200, 400, 800, 1600, 3000]
    fig, ax = plt.subplots(layout="constrained")
    for make, color, name in (
        (BernoulliNB, C.aqua, "naive Bayes"),
        (logistic, C.blue, "logistic"),
    ):
        rng = np.random.default_rng(0)
        train, cv = [], []
        for m in sizes:
            errors = []
            for _ in range(10 if m < 3000 else 1):
                pick = rng.choice(3000, m, replace=False)
                model = make().fit(X[pick], y[pick])
                errors.append(
                    (
                        np.mean(model.predict(X[pick]) != y[pick]),
                        np.mean(model.predict(X_cv) != y_cv),
                    )
                )
            train.append(100 * np.mean(errors, axis=0)[0])
            cv.append(100 * np.mean(errors, axis=0)[1])
        ax.plot(sizes, cv, "o-", color=color, label=f"{name}, validation")
        ax.plot(sizes, train, "--", color=color, label=f"{name}, training")
    ax.set(
        xscale="log", xlabel="training emails (log scale)", ylabel="error in percent"
    )
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_title("Is it worth collecting more emails?")
    ax.legend()
    save(fig, __file__, "11_learning_curves.svg")


def rates(p, t):
    flagged = p >= t
    tp, fp = np.sum(flagged & (y_cv == 1)), np.sum(flagged & (y_cv == 0))
    return tp / max(tp + fp, 1), tp / np.sum(y_cv == 1), fp / np.sum(y_cv == 0)


def draw_threshold(p):
    ts = np.linspace(0.02, 0.98, 200)
    precision, recall, _ = np.array([rates(p, t) for t in ts]).T
    f1 = 2 * precision * recall / (precision + recall)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    left.plot(ts, precision, color=C.blue, label="precision")
    left.plot(ts, recall, color=C.orange, label="recall")
    left.plot(ts, f1, color=C.gray, ls="--", label="$F_1$")
    left.set(title="Moving the threshold", xlabel="threshold", ylim=(0.4, 1.02))
    left.legend(loc="lower left")
    prevalence = np.logspace(-3, np.log10(0.5), 200)
    for t, color in ((0.3, C.aqua), (0.5, C.violet)):
        _, r, f = rates(p, t)
        right.semilogx(
            100 * prevalence,
            r * prevalence / (r * prevalence + f * (1 - prevalence)),
            color=color,
            label=f"threshold {t}",
        )
    right.set(
        title="Same filter, rarer spam",
        xlabel="percent of emails that are spam",
        ylabel="precision",
    )
    right.set_xticks([0.1, 1, 10, 50], ["0.1", "1", "10", "50"])
    right.legend(loc="lower right")
    save(fig, __file__, "11_threshold.svg")


def draw_calibration(p_logistic, p_bayes):
    edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.6), sharey=True, layout="constrained"
    )
    for ax, p, title, color in (
        (axes[0], p_logistic, "Logistic regression", C.blue),
        (axes[1], p_bayes, "Naive Bayes", C.aqua),
    ):
        ax.plot([0, 1], [0, 1], color=C.gray, lw=1, ls="--")
        for low, high in pairwise(edges):
            inside = (p >= low) & (p < high)
            if inside.any():
                n, px, py = inside.sum(), p[inside].mean(), y_cv[inside].mean()
                ax.scatter(px, py, s=20 + n, color=color, alpha=0.6, lw=0)
                right, above = px < 0.75, py < 0.75
                gap = 6 + np.sqrt(n) / 2
                ax.annotate(
                    str(n),
                    (px, py),
                    (gap if right else -gap, gap if above else -gap - 4),
                    textcoords="offset points",
                    ha="left" if right else "right",
                    color=C.ink,
                    fontsize=10,
                )
        ax.set(
            title=title,
            xlabel="mean predicted probability",
            xlim=(-0.08, 1.08),
            ylim=(-0.1, 1.1),
        )
    axes[0].set_ylabel("fraction that is spam")
    save(fig, __file__, "11_calibration.svg")


if __name__ == "__main__":
    use_style()
    draw_words()
    draw_learning_curves()
    scores = logistic().fit(X, y).predict_proba(X_cv)[:, 1]
    draw_threshold(scores)
    draw_calibration(scores, BernoulliNB().fit(X, y).predict_proba(X_cv)[:, 1])
