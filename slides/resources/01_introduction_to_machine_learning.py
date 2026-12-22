"""Figures for the introduction: houses, cell nuclei, clusters and two mixed signals."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import FastICA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style


def houses():
    """Size in 1000 square feet and price in $1000 of 47 houses from exercise 1."""
    size, _, price = np.loadtxt(ROOT / "src/exercise_1/data/data2.txt", delimiter=",").T
    return size / 1000, price / 1000


def split_errors(size, price, n_splits=1000, n_test=12):
    """Mean absolute test error of the line and of the training mean, for random splits."""
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(n_splits):
        order = rng.permutation(len(size))
        test, train = order[:n_test], order[n_test:]
        line = np.polyval(np.polyfit(size[train], price[train], 1), size[test])
        mean = price[train].mean()
        errors.append([abs(line - price[test]).mean(), abs(mean - price[test]).mean()])
    return np.array(errors)


def nuclei():
    """Mean radius and texture of the cell nuclei, and whether the tumour was malignant."""
    data = load_breast_cancer()
    return data.data[:, :2], data.target == 0


def mixed_signals():
    """Two sources and two microphones that hear different mixtures of them."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 8, 2000)
    sources = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t))]
    sources = sources + 0.1 * rng.normal(size=sources.shape)
    sources = (sources - sources.mean(0)) / sources.std(0)
    return t, sources, sources @ np.array([[1.0, 1.0], [0.5, 2.0]]).T


def separate(mixtures):
    """Uncorrelated components from the SVD, and independent ones from ICA."""
    centred = mixtures - mixtures.mean(0)
    u = np.linalg.svd(centred, full_matrices=False)[0] * np.sqrt(len(centred))
    ica = FastICA(2, whiten="unit-variance", random_state=0).fit_transform(centred)
    return u, ica


def match(sources, found):
    """Absolute correlation between every source (row) and every component (column)."""
    return abs(np.corrcoef(sources.T, found.T)[:2, 2:])


def plot_houses():
    size, price = houses()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.linspace(0.75, 4.6, 200)
    left.scatter(size, price, color=C.blue, s=28, label="47 sold houses")
    left.plot(
        x, np.polyval(np.polyfit(size, price, 1), x), color=C.orange, label="line"
    )
    parabola = np.polyval(np.polyfit(size, price, 2), x)
    left.plot(x, parabola, color=C.aqua, ls="--", label="parabola")
    guess = np.polyval(np.polyfit(size, price, 1), 0.75)
    left.plot([0.75], [guess], "o", color=C.red, zorder=5)
    left.annotate(
        f"750 sq ft:\nabout ${guess:.0f} 000",
        (0.75, guess),
        (0.6, 390),
        color=C.red,
        arrowprops={"arrowstyle": "-", "color": C.red},
    )
    left.set(
        xlabel="size (1000 square feet)",
        ylabel="price ($1000)",
        title="A rule learned from examples",
    )
    left.legend(loc="lower right")
    line, mean = split_errors(size, price).T
    bins = np.arange(20, 175, 5)
    right.hist(mean, bins, color=C.light, label="always the mean price")
    right.hist(line, bins, color=C.orange, alpha=0.75, label="line")
    right.set(
        xlabel="mean absolute error on 12 unseen houses ($1000)",
        ylabel="number of random splits",
        title="Judged on houses it has not seen",
    )
    right.legend()
    save(fig, __file__, "01_houses.svg")


def plot_nuclei():
    x, malignant = nuclei()
    rng = np.random.default_rng(1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    jitter = malignant + rng.uniform(-0.06, 0.06, len(x))
    r = np.linspace(6, 29, 300)
    one = make_pipeline(StandardScaler(), LogisticRegression()).fit(x[:, :1], malignant)
    for flag, colour, name in (
        (False, C.blue, "benign"),
        (True, C.orange, "malignant"),
    ):
        left.scatter(
            x[malignant == flag, 0],
            jitter[malignant == flag],
            s=9,
            color=colour,
            alpha=0.5,
        )
        right.scatter(
            *x[malignant == flag].T, s=14, color=colour, alpha=0.6, label=name
        )
    left.plot(
        r,
        one.predict_proba(r[:, None])[:, 1],
        color=C.ink,
        label="estimated probability",
    )
    left.set(
        xlabel="mean radius of the cell nuclei",
        yticks=[0, 0.5, 1],
        title="One feature: a threshold",
    )
    left.set_yticklabels(["benign 0", "0.5", "malignant 1"])
    left.legend(loc="center right")
    both = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, malignant)
    g1, g2 = np.meshgrid(r, np.linspace(9, 40, 200))
    p = both.predict_proba(np.c_[g1.ravel(), g2.ravel()])[:, 1].reshape(g1.shape)
    right.contour(g1, g2, p, levels=[0.5], colors=[C.ink], linewidths=2)
    right.set(xlabel="mean radius", ylabel="mean texture", title="Two features: a line")
    right.legend(loc="upper right")
    save(fig, __file__, "01_nuclei.svg")


def plot_clusters():
    x, malignant = nuclei()
    group = make_pipeline(
        StandardScaler(), KMeans(2, n_init=20, random_state=0)
    ).fit_predict(x)
    group = group == group[np.argmax(x[:, 0])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    axes[0].scatter(*x.T, s=12, color=C.gray, alpha=0.6)
    axes[1].scatter(*x.T, s=12, c=np.where(group, C.violet, C.aqua), alpha=0.6)
    axes[2].scatter(*x.T, s=12, c=np.where(malignant, C.orange, C.blue), alpha=0.6)
    titles = (
        "What the algorithm sees",
        "Two groups found by k-means",
        "The diagnosis it never saw",
    )
    for ax, title in zip(axes, titles):
        ax.set(xlabel="mean radius", title=title)
    axes[0].set_ylabel("mean texture")
    save(fig, __file__, "01_clusters.svg")


def plot_party():
    t, sources, mixtures = mixed_signals()
    svd, ica = separate(mixtures)
    fig, axes = plt.subplots(2, 4, figsize=(13, 4), sharex=True)
    titles = "Two sources", "Two microphones", "SVD: uncorrelated", "ICA: independent"
    colours = C.blue, C.gray, C.red, C.orange
    for column, (signal, title, colour) in enumerate(
        zip((sources, mixtures, svd, ica), titles, colours)
    ):
        for row in range(2):
            axes[row, column].plot(t, signal[:, row], color=colour, lw=0.9)
            axes[row, column].set_yticks([])
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel("time")
    save(fig, __file__, "01_cocktail_party.svg")


if __name__ == "__main__":
    use_style()
    plot_houses()
    plot_nuclei()
    plot_clusters()
    plot_party()
