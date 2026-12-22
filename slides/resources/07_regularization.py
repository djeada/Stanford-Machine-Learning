"""Figures for slides/07_regularization.md.

python slides/resources/07_regularization.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style


def microchips():
    data = np.loadtxt(ROOT / "src/exercise_2/data/data2.txt", delimiter=",")
    return data[:, 0], data[:, 1], data[:, 2]


def monomials(a, b, degree=6):
    """1, x1, x2, x1^2, x1 x2, x2^2, ... up to the given degree: 28 columns for degree 6."""
    return np.stack(
        [a ** (i - j) * b**j for i in range(degree + 1) for j in range(i + 1)], axis=-1
    )


def log_loss(theta, X, y):
    z = X @ theta
    return np.mean(np.logaddexp(0, z) - y * z)


def fit(X, y, lam):
    """Newton's method with step halving on the course's penalized cost."""
    m, n = X.shape
    theta, penalty = np.zeros(n), lam * np.diag([0.0] + [1.0] * (n - 1))

    def J(t):
        return log_loss(t, X, y) + t @ penalty @ t / (2 * m)

    for _ in range(60):
        h = expit(X @ theta)
        gradient = X.T @ (h - y) + penalty @ theta
        step = np.linalg.solve((X.T * (h * (1 - h))) @ X + penalty, gradient)
        while J(theta - step) > J(theta) + 1e-14 and np.abs(step).max() > 1e-9:
            step = step / 2
        theta = theta - step
        if np.abs(gradient).max() < 1e-10:
            break
    return theta


def cross_validated_loss(X, y, lam, repeats=10, k=10):
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(repeats):
        fold = np.empty(len(y), int)
        for label in (0, 1):
            members = rng.permutation(np.flatnonzero(y == label))
            fold[members] = np.arange(len(members)) % k
        for f in range(k):
            out = fold == f
            total += log_loss(fit(X[~out], y[~out], lam), X[out], y[out]) * out.sum()
    return total / (repeats * len(y))


def boundaries():
    a, b, y = microchips()
    X = monomials(a, b)
    grid = np.meshgrid(np.linspace(-1.05, 1.3, 400), np.linspace(-1.0, 1.3, 400))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, lam, name in zip(
        axes,
        [0, 0.1, 100],
        ["overfitting", "a good compromise", "underfitting"],
        strict=True,
    ):
        theta = fit(X, y, lam)
        ax.plot(a[y == 1], b[y == 1], "s", color=C.orange, ms=4.5, label="passed")
        ax.plot(a[y == 0], b[y == 0], "o", color=C.blue, ms=4.5, label="failed")
        score = monomials(*grid) @ theta
        ax.contour(*grid, score, levels=[0], colors=[C.ink])
        ax.contourf(*grid, score, levels=[0, np.inf], colors=[C.orange], alpha=0.12)
        ax.set(title=rf"$\lambda={lam}$: {name}", xlabel="test 1")
        print(
            lam,
            "correct",
            np.mean((X @ theta >= 0) == y),
            "largest",
            np.abs(theta[1:]).max(),
        )
    axes[0].set_ylabel("test 2")
    axes[0].legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    save(fig, __file__, "07_boundaries.svg")


def loss_against_lambda():
    a, b, y = microchips()
    X = monomials(a, b)
    lams = np.logspace(-4, 3, 22)
    thetas = np.array([fit(X, y, lam) for lam in lams])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    held_out = [cross_validated_loss(X, y, lam) for lam in lams]
    left.semilogx(
        lams, [log_loss(t, X, y) for t in thetas], color=C.gray, label="training chips"
    )
    left.semilogx(lams, held_out, color=C.red, label="held-out chips")
    left.plot(lams[np.argmin(held_out)], min(held_out), "o", color=C.red)
    left.axhline(np.log(2), color=C.light, lw=1.2)
    left.text(
        1.3e-4, np.log(2) + 0.012, "always answering h = 0.5", color=C.gray, fontsize=9
    )
    left.set(
        title="Average log loss without the penalty",
        xlabel=r"$\lambda$",
        ylim=(0.2, 0.78),
    )
    left.legend(loc="lower right")
    right.semilogx(lams, thetas[:, 1:], color=C.blue, lw=1, alpha=0.6)
    right.axhline(0, color=C.gray, lw=1)
    right.set(
        title="The 27 penalized parameters",
        xlabel=r"$\lambda$",
        ylabel=r"$\theta_j$",
        ylim=(-25, 25),
    )
    print("best lambda", lams[np.argmin(held_out)], min(held_out))
    save(fig, __file__, "07_lambda.svg")


def hand_example():
    slope = np.linspace(-0.6, 3.6, 300)
    data, penalty = (slope - 2) ** 2 / 3, 2 * slope**2 / 6
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(slope, data, color=C.blue, label="data term")
    left.plot(slope, penalty, color=C.gray, ls="--", label="penalty")
    left.plot(slope, data + penalty, color=C.orange, label="sum")
    left.plot([2, 1], [0, 2 / 3], "o", color=C.ink, ms=6)
    left.set(
        title=r"Three points, $\lambda=2$",
        xlabel=r"slope $\theta_1$",
        ylabel=r"$J$",
        ylim=(-0.1, 3),
    )
    left.legend(loc="upper center")
    lam = np.linspace(0, 16, 300)
    right.plot(lam, 4 / (2 + lam), color=C.orange, label=r"squares: $4/(2+\lambda)$")
    right.plot(
        lam,
        np.maximum(2 - lam / 4, 0),
        color=C.violet,
        label=r"absolute values: $\max(0,\ 2-\lambda/4)$",
    )
    right.set(title="The best slope", xlabel=r"$\lambda$", ylabel=r"slope $\theta_1$")
    right.legend()
    save(fig, __file__, "07_hand_example.svg")


def diabetes_paths():
    data = load_diabetes(scaled=False)
    X = (data.data - data.data.mean(0)) / data.data.std(0)
    names = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
    colors = {"bmi": C.orange, "s5": C.violet, "s1": C.red, "s2": C.aqua, "bp": C.blue}
    m = len(X)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    ridge = np.logspace(-1, 5, 60)
    lasso = np.logspace(0, 4.7, 60)
    paths = [
        [Ridge(alpha=lam).fit(X, data.target).coef_ for lam in ridge],
        [
            Lasso(alpha=lam / (2 * m), max_iter=100000).fit(X, data.target).coef_
            for lam in lasso
        ],
    ]
    for ax, lams, path in zip(axes, [ridge, lasso], paths, strict=True):
        for j, name in enumerate(names):
            label = (
                name
                if name in colors
                else ("the other five" if name == "age" else None)
            )
            color = colors.get(name, "#b5b5b5")
            ax.semilogx(lams, np.array(path)[:, j], color=color, label=label)
        ax.axhline(0, color=C.gray, lw=0.8)
        ax.set_xlabel(r"$\lambda$")
    axes[0].set(title="Squares (ridge)", ylabel=r"$\theta_j$ per standard deviation")
    axes[1].set_title("Absolute values (lasso)")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    save(fig, __file__, "07_ridge_and_lasso.svg")


if __name__ == "__main__":
    use_style()
    boundaries()
    loss_against_lambda()
    hand_example()
    diabetes_paths()
