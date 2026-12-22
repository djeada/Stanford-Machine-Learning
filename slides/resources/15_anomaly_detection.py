"""Figures for note 15: Gaussian anomaly detection on the servers of exercise 8."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style

mat = loadmat(ROOT / "src/exercise_8/data/data1.mat")
X, X_cv, y_cv = mat["X"], mat["Xval"], mat["yval"][:, 0].astype(int)


def density(Z, mean, cov):
    delta = Z - mean
    distance = np.sum(delta * np.linalg.solve(cov, delta[..., None])[..., 0], axis=-1)
    return np.exp(-distance / 2) / np.sqrt(np.linalg.det(2 * np.pi * cov))


def ellipse(mean, cov, radius):
    """Points at Mahalanobis distance ``radius`` from the mean."""
    angle = np.linspace(0, 2 * np.pi, 300)
    return mean[:, None] + radius * np.linalg.cholesky(cov) @ [
        np.cos(angle),
        np.sin(angle),
    ]


MEAN, DIAGONAL = X.mean(axis=0), np.diag(X.var(axis=0))
LIMIT = 1e-4


def draw_servers():
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5), sharex=True, sharey=True, layout="constrained"
    )
    axes[0].plot(*X.T, "o", ms=4, color=C.blue)
    axes[0].set_title("307 unlabelled servers")
    axes[1].plot(*X_cv[y_cv == 0].T, "o", ms=4, color=C.blue, label="normal")
    axes[1].plot(*X_cv[y_cv == 1].T, "X", ms=9, color=C.red, label="labelled anomaly")
    axes[1].set_title("307 labelled servers")
    axes[1].legend(loc="upper left")
    peak = 1 / np.sqrt(np.linalg.det(2 * np.pi * DIAGONAL))
    for ax in axes:
        for value in (1e-2, LIMIT, 1e-8):
            curve = ellipse(MEAN, DIAGONAL, np.sqrt(2 * np.log(peak / value)))
            bold = value == LIMIT
            ax.plot(*curve, color=C.orange if bold else C.gray, lw=2 if bold else 1)
        ax.set(xlabel="latency (ms)", xlim=(-1, 30), ylim=(3, 26))
    axes[0].set_ylabel("throughput (Mb/s)")
    save(fig, __file__, "15_servers.svg")


def draw_epsilon():
    p = density(X_cv, MEAN, DIAGONAL)
    grid = np.logspace(-12, -1.1, 400)
    flagged = p < grid[:, None]
    tp, fp = (flagged & (y_cv == 1)).sum(axis=1), (flagged & (y_cv == 0)).sum(axis=1)
    fig, ax = plt.subplots(layout="constrained")
    ax.semilogx(grid, tp / (tp + fp), color=C.blue, label="precision")
    ax.semilogx(grid, tp / 9, color=C.orange, label="recall")
    ax.semilogx(grid, 2 * tp / (tp + fp + 9), color=C.gray, ls="--", label="$F_1$")
    ax.axvspan(1.66e-5, 4.98e-4, color=C.light, alpha=0.5, lw=0)
    ax.set(xlabel=r"threshold $\varepsilon$ (log scale)", ylim=(0, 1.05))
    ax.set_title(r"Choosing $\varepsilon$ on the labelled servers")
    ax.legend(loc="center left")
    save(fig, __file__, "15_epsilon.svg")


def draw_covariance():
    six = np.array(
        [[0.5, 1.2], [0.6, 1.4], [0.8, 1.3], [0.7, 1.5], [0.9, 1.7], [0.6, 1.3]]
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    mean, full = six.mean(axis=0), np.cov(six.T, bias=True)
    left.plot(*six.T, "o", color=C.blue)
    left.plot(
        *ellipse(mean, np.diag(np.diag(full)), 2),
        color=C.gray,
        ls="--",
        label="diagonal",
    )
    left.plot(*ellipse(mean, full, 2), color=C.orange, label=r"full $\Sigma$")
    left.plot(0.85, 1.2, "X", ms=11, color=C.red)
    left.annotate(
        "busy CPU,\nlittle memory", (0.85, 1.2), (0.84, 1.1), color=C.red, va="top"
    )
    left.set(title="An unusual combination", xlabel="CPU load", ylabel="memory use")
    left.set(xlim=(0.35, 1.08), ylim=(0.98, 1.85))
    left.legend(loc="upper left")
    keep = density(X, MEAN, DIAGONAL) >= LIMIT
    right.plot(*X[keep].T, "o", ms=3.5, color=C.blue)
    right.plot(*X[~keep].T, "X", ms=9, color=C.red, label="six outliers")
    for data, color, name in (
        (X, C.gray, "fitted to all"),
        (X[keep], C.orange, "without the six"),
    ):
        right.plot(
            *ellipse(data.mean(axis=0), np.cov(data.T, bias=True), 3),
            color=color,
            label=name,
        )
    right.set(
        title="Six outliers bend the fit",
        xlabel="latency (ms)",
        ylabel="throughput (Mb/s)",
    )
    right.legend(loc="upper right")
    save(fig, __file__, "15_covariance.svg")


def draw_log_transform():
    counts = (
        loadmat(ROOT / "src/exercise_6/data/spamTrain.mat")["X"]
        .sum(axis=1)
        .astype(float)
    )
    counts = counts[counts > 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, values, label in (
        (axes[0], counts, "vocabulary words in an email"),
        (axes[1], np.log(counts), "logarithm of that number"),
    ):
        mean, std = values.mean(), values.std()
        q = np.linspace(min(values.min(), mean - 3 * std), values.max(), 400)
        ax.hist(values, bins=45, density=True, color=C.blue, alpha=0.45)
        ax.plot(
            q,
            np.exp(-(((q - mean) / std) ** 2) / 2) / std / np.sqrt(2 * np.pi),
            color=C.orange,
        )
        ax.set(xlabel=label, yticks=[])
    axes[0].set_title("A poor match")
    axes[1].set_title("A better one")
    save(fig, __file__, "15_log_transform.svg")


if __name__ == "__main__":
    use_style()
    draw_servers()
    draw_epsilon()
    draw_covariance()
    draw_log_transform()
