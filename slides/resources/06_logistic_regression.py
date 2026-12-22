"""Figures for slides/06_logistic_regression.md.

python slides/resources/06_logistic_regression.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_iris

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style


def cost(theta, X, y):
    z = X @ theta
    return np.mean(np.logaddexp(0, z) - y * z)


def newton(X, y, lam=0.0):
    """Minimize the (penalized) logistic cost; theta[0] is not penalized."""
    theta = np.zeros(X.shape[1])
    penalty = lam * np.diag([0.0] + [1.0] * (X.shape[1] - 1))
    for _ in range(50):
        h = expit(X @ theta)
        gradient = X.T @ (h - y) + penalty @ theta
        hessian = (X.T * (h * (1 - h))) @ X + penalty
        theta = theta - np.linalg.solve(hessian, gradient)
    return theta


def ones(x):
    return np.column_stack([np.ones(len(x)), x])


def line_and_sigmoid():
    size = np.array([1, 1.5, 2, 2.5, 3, 3.8, 3.4, 4, 4.5, 5, 5.5, 6])
    y = np.repeat([0.0, 1.0], 6)
    size_more = np.r_[size, 14, 15, 16]
    y_more = np.r_[y, 1, 1, 1]
    grid = np.linspace(0, 17, 600)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

    def line(a, b):
        return np.polynomial.Polynomial.fit(a, b, 1).convert().coef

    fits = [line, lambda a, b: newton(ones(a), b)]
    curves = [lambda t: t[0] + t[1] * grid, lambda t: expit(t[0] + t[1] * grid)]
    for ax, fit, curve, title in zip(
        axes, fits, curves, ["Straight line", "Logistic regression"], strict=True
    ):
        for a, b, color, style, label in [
            (size, y, C.gray, "--", "without the three large tumours"),
            (size_more, y_more, C.orange, "-", "with them"),
        ]:
            theta = fit(a, b)
            level = 0.5 if fit is line else 0.0
            cut = (level - theta[0]) / theta[1]
            ax.plot(grid, curve(theta), color=color, ls=style, label=label)
            ax.plot([cut, cut], [-0.3, 0.5], color=color, lw=1.2, ls=":")
        ax.axhline(0.5, color=C.light, lw=1.2)
        ax.plot(size_more[y_more == 0], y_more[y_more == 0], "o", color=C.blue)
        ax.plot(size_more[y_more == 1], y_more[y_more == 1], "s", color=C.red)
        ax.set(title=title, xlabel="tumour size (made-up data)", ylim=(-0.3, 1.35))
        ax.legend(loc="center right", bbox_to_anchor=(1, 0.33))
    axes[0].set_ylabel("0 = benign, 1 = malignant")
    save(fig, __file__, "06_line_and_sigmoid.svg")


def losses():
    z = np.linspace(-6, 6, 400)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(z, np.logaddexp(0, -z), color=C.orange, label=r"$-\log h$")
    left.plot(z, (expit(z) - 1) ** 2 / 2, color=C.gray, ls="--", label=r"$(h-1)^2/2$")
    left.set(
        title="Loss of one example with y = 1",
        xlabel=r"score $z=\theta^Tx$",
        ylabel="loss",
    )
    left.legend()
    x = np.array([-2.0, -1, 1, 2])
    y = np.array([0.0, 1, 0, 1])
    slope = np.linspace(-6, 6, 500)
    log_loss = [cost(np.array([s]), x[:, None], y) for s in slope]
    square = [np.mean((expit(s * x) - y) ** 2) / 2 for s in slope]
    right.plot(slope, log_loss, color=C.orange, label="log loss")
    right.plot(slope, square, color=C.gray, ls="--", label="squared error")
    best = newton(ones(x), y)[1]
    right.plot(best, np.min(log_loss), "o", color=C.orange)
    right.annotate(
        f"minimum at {best:.2f}",
        (best, np.min(log_loss)),
        (-5.9, 0.85),
        color=C.gray,
        arrowprops={"arrowstyle": "-", "color": C.gray},
    )
    right.set(
        title="Cost of the four students",
        xlabel=r"slope $\theta_1$, with $\theta_0=0$",
        ylabel=r"$J$",
        ylim=(0, 3),
    )
    right.legend(loc="upper center", bbox_to_anchor=(0.58, 1))
    save(fig, __file__, "06_losses.svg")


def exams():
    data = np.loadtxt(ROOT / "src/exercise_2/data/data1.txt", delimiter=",")
    scores, y = data[:, :2], data[:, 2]
    theta = newton(ones(scores), y)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    a, b = np.meshgrid(np.linspace(28, 102, 200), np.linspace(28, 102, 200))
    p = expit(theta[0] + theta[1] * a + theta[2] * b)
    lines = left.contour(
        a,
        b,
        p,
        levels=[0.1, 0.5, 0.9],
        colors=[C.gray, C.ink, C.gray],
        linewidths=[1, 2, 1],
    )
    left.clabel(lines, fmt=lambda v: f"h = {v:g}", fontsize=9)
    left.plot(*scores[y == 0].T, "o", color=C.blue, ms=5, label="not admitted")
    left.plot(*scores[y == 1].T, "s", color=C.orange, ms=5, label="admitted")
    left.set(title="100 applicants", xlabel="score in exam 1", ylabel="score in exam 2")
    left.legend(loc="lower left", bbox_to_anchor=(0, 0), frameon=True, fontsize=9)

    scaled = (scores - scores.mean(0)) / scores.std(0)
    for X, rate, color, label in [
        (ones(scores), 0.001, C.red, r"raw scores, $\alpha=0.001$"),
        (ones(scaled), 1.0, C.aqua, r"standardized, $\alpha=1$"),
    ]:
        t = np.zeros(3)
        history = [cost(t, X, y)]
        for _ in range(10000):
            t = t - rate * X.T @ (expit(X @ t) - y) / len(y)
            history.append(cost(t, X, y))
        print(label, history[400], history[-1])
        right.semilogx(
            np.arange(1, len(history) + 1), history, color=color, label=label
        )
    right.axhline(
        cost(theta, ones(scores), y), color=C.gray, ls=":", label="minimum 0.2035"
    )
    right.set(
        title="Gradient descent",
        xlabel="step",
        ylabel=r"cost $J(\theta)$",
        ylim=(0.15, 0.75),
    )
    right.legend(loc="center right", bbox_to_anchor=(1, 0.42))
    fig.tight_layout()
    save(fig, __file__, "06_exams.svg")


def one_vs_all():
    iris = load_iris()
    petals, kind = iris.data[:, 2:], iris.target
    thetas = [newton(ones(petals), (kind == k).astype(float), 1.0) for k in range(3)]
    colors, marks = [C.blue, C.orange, C.aqua], ["o", "s", "^"]
    a, b = np.meshgrid(np.linspace(0.5, 7.4, 400), np.linspace(-0.1, 2.7, 400))
    score = np.array([t[0] + t[1] * a + t[2] * b for t in thetas])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for k, name in enumerate(iris.target_names):
        axes[0].contour(a, b, score[k], levels=[0], colors=[colors[k]])
    axes[1].contourf(
        a, b, score.argmax(0), levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.18
    )
    for ax in axes:
        for k, name in enumerate(iris.target_names):
            ax.plot(
                *petals[kind == k].T,
                marks[k],
                color=colors[k],
                ms=5,
                alpha=0.8,
                label=name,
            )
        ax.set_xlabel("petal length (cm)")
    axes[0].set(
        title="Three classifiers, each one against the rest", ylabel="petal width (cm)"
    )
    axes[1].set_title("The largest score wins")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, __file__, "06_one_vs_all.svg")


if __name__ == "__main__":
    use_style()
    line_and_sigmoid()
    losses()
    exams()
    one_vs_all()
