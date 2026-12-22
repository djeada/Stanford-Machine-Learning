"""Figures for note 10: bias, variance and learning curves on the dam data of exercise 5."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style

data = loadmat(ROOT / "src/exercise_5/data/data.mat")
x, y, x_cv, y_cv = (data[k][:, 0] for k in ("X", "y", "Xval", "yval"))


def fit(x, y, degree, lam=0.0):
    """Regularized polynomial with standardized powers; returns the hypothesis."""
    powers = np.arange(1, degree + 1)
    raw = x[:, None] ** powers
    mean, std = raw.mean(axis=0), raw.std(axis=0)

    def design(q):
        return np.column_stack([np.ones(len(q)), (q[:, None] ** powers - mean) / std])

    A = design(x)
    if lam == 0:
        theta = np.linalg.lstsq(A, y, rcond=None)[0]
    else:
        penalty = lam * np.eye(degree + 1)
        penalty[0, 0] = 0
        theta = np.linalg.solve(A.T @ A + penalty, A.T @ y)
    return lambda q: design(np.atleast_1d(q)) @ theta


def J(h, x, y):
    return np.mean((h(x) - y) ** 2) / 2


def draw_fits():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True, layout="constrained")
    cases = [
        (1, 0, "Line: high bias"),
        (8, 0, "Degree 8: high variance"),
        (8, 3, r"Degree 8, $\lambda=3$"),
    ]
    q = np.linspace(-52, 47, 600)
    for ax, (degree, lam, title) in zip(axes, cases):
        h = fit(x, y, degree, lam)
        ax.plot(q, h(q), color=C.orange)
        ax.plot(x, y, "o", color=C.blue, label="training")
        ax.plot(x_cv, y_cv, "o", mfc="none", color=C.gray, ms=5, label="validation")
        ax.set(title=title, xlabel="change of water level", ylim=(-13, 68))
        ax.text(
            0.04,
            0.94,
            f"$J_{{train}}={J(h, x, y):.2f}$\n$J_{{cv}}={J(h, x_cv, y_cv):.2f}$",
            transform=ax.transAxes,
            va="top",
            fontsize=13,
        )
    axes[0].set_ylabel("water flowing out")
    axes[0].legend(loc="lower right")
    save(fig, __file__, "10_fits.svg")


def draw_selection():
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), sharey=True, layout="constrained"
    )
    degrees = np.arange(1, 10)
    lams = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000])
    for ax, grid, hs in (
        (left, degrees, [fit(x, y, d) for d in degrees]),
        (right, lams, [fit(x, y, 8, lam) for lam in lams]),
    ):
        train = [J(h, x, y) for h in hs]
        cv = [J(h, x_cv, y_cv) for h in hs]
        ax.semilogy(grid, train, "o-", ms=5, color=C.blue, label="$J_{train}$")
        ax.semilogy(grid, cv, "o-", ms=5, color=C.orange, label="$J_{cv}$")
        best = int(np.argmin(cv))
        ax.plot(grid[best], cv[best], "o", ms=14, mfc="none", color=C.ink)
    left.set(
        title="Unregularized polynomials",
        xlabel="degree $d$",
        ylabel="error (log scale)",
    )
    left.text(1.0, 0.03, "high bias", color=C.gray)
    left.text(7.0, 0.35, "high variance", color=C.gray)
    right.set(
        title="Degree 8 with a penalty", xlabel=r"$\lambda$ (log scale)", xscale="log"
    )
    right.text(0.0012, 1.1, "high variance", color=C.gray)
    right.text(70, 20, "high bias", color=C.gray)
    left.legend(loc="lower center")
    save(fig, __file__, "10_selection.svg")


def median_curves(degree, lam, sizes, repeats=400):
    """Hold out 11 of the 33 train+validation points at random, fit on m of the rest."""
    x_all, y_all = np.r_[x, x_cv], np.r_[y, y_cv]
    rng = np.random.default_rng(0)
    out = []
    for m in sizes:
        scores = []
        for _ in range(repeats):
            order = rng.permutation(33)
            held, used = order[:11], order[11 : 11 + m]
            h = fit(x_all[used], y_all[used], degree, lam)
            scores.append(
                (J(h, x_all[used], y_all[used]), J(h, x_all[held], y_all[held]))
            )
        out.append(np.percentile(scores, [25, 50, 75], axis=0))
    return np.array(out)


def draw_learning_curves():
    sizes = np.arange(5, 23)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, (degree, lam, title) in zip(
        axes,
        [
            (1, 0, "Line: more data does not help"),
            (8, 0.01, "Degree 8: more data helps"),
        ],
    ):
        curves = median_curves(degree, lam, sizes)
        for k, (color, label) in enumerate(
            [(C.blue, "training"), (C.orange, "held-out")]
        ):
            ax.plot(sizes, curves[:, 1, k], color=color, label=label)
            ax.fill_between(
                sizes, curves[:, 0, k], curves[:, 2, k], color=color, alpha=0.15, lw=0
            )
        ax.set(title=title, xlabel="training examples $m$", ylim=(0, 65))
    for ax in axes:
        ax.set_xticks(range(6, 23, 4))
    axes[0].set_ylabel("error $J$")
    axes[1].legend()
    save(fig, __file__, "10_learning_curves.svg")


if __name__ == "__main__":
    use_style()
    draw_fits()
    draw_selection()
    draw_learning_curves()
