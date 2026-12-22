"""Figures for linear regression with one variable: cost, descent, step size, food trucks."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style

X3 = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
Y3 = np.array([1.0, 2.0, 2.0])


def cost(theta, x, y):
    return np.mean((x @ theta - y) ** 2) / 2


def descend(x, y, alpha, steps, start=(0.0, 0.0)):
    """All parameter vectors visited by gradient descent, the start included."""
    path = [np.array(start, dtype=float)]
    for _ in range(steps):
        path.append(path[-1] - alpha * x.T @ (x @ path[-1] - y) / len(y))
    return np.array(path)


def trucks():
    """City population in 10 000s and food truck profit in $10 000s, from exercise 1."""
    population, profit = np.loadtxt(
        ROOT / "src/exercise_1/data/data1.txt", delimiter=","
    ).T
    return np.c_[np.ones(len(population)), population], profit


def plot_cost():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.array([0, 3.5])
    choices = (0.0, C.red, "0"), (0.5, C.aqua, "0.5"), (1.0, C.violet, "1")
    for slope, colour, name in choices:
        left.plot(x, slope * x, color=colour, label=rf"$\theta_1={name}$")
        right.plot(
            slope,
            cost(np.array([0, slope]), X3, Y3),
            "o",
            color=colour,
            ms=10,
            zorder=3,
        )
    for xi, yi in zip(X3[:, 1], Y3):
        left.plot([xi, xi], [0.5 * xi, yi], color=C.gray, lw=1.2, ls=":")
    left.plot(X3[:, 1], Y3, "o", color=C.blue, ms=9, zorder=4)
    left.set(
        xlabel="$x$: size (1000 sq ft)",
        ylabel="$y$: price (\\$100 000)",
        title="Three lines through the origin",
    )
    left.legend(loc="upper left")
    slopes = np.linspace(-0.3, 1.9, 200)
    right.plot(
        slopes, [cost(np.array([0, s]), X3, Y3) for s in slopes], color=C.ink, zorder=2
    )
    right.axvline(11 / 14, color=C.gray, ls="--", lw=1)
    right.text(0.81, 1.8, "lowest at 11/14", color=C.gray)
    right.set(
        xlabel=r"$\theta_1$",
        ylabel=r"$J(0,\theta_1)$",
        title="Each line is one point of the cost",
    )
    save(fig, __file__, "02_cost_of_a_slope.svg")


def grid(t0, t1):
    a, b = np.meshgrid(t0, t1)
    residual = a[..., None] + b[..., None] * X3[:, 1] - Y3
    return a, b, (residual**2).mean(-1) / 2


def plot_descent():
    fig = plt.figure(figsize=(12, 4.8))
    bowl = fig.add_subplot(1, 2, 1, projection="3d")
    a, b, j = grid(np.linspace(-3, 4.5, 60), np.linspace(-1.2, 2.2, 60))
    bowl.plot_surface(a, b, j, cmap=BLUES, alpha=0.9, lw=0)
    bowl.set(
        xlabel=r"$\theta_0$", ylabel=r"$\theta_1$", title="The cost is a stretched bowl"
    )
    bowl.set_zlabel("$J$")
    bowl.view_init(28, -125)
    ax = fig.add_subplot(1, 2, 2)
    a, b, j = grid(np.linspace(-0.4, 1.5, 200), np.linspace(-0.15, 0.95, 200))
    ax.contour(
        a,
        b,
        j,
        levels=[0.03, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 2.5],
        cmap=BLUES,
        linewidths=1.2,
    )
    path = descend(X3, Y3, 0.1, 1000)
    ax.plot(*path.T, color=C.orange)
    ax.plot(*path[:11].T, "o", color=C.orange, ms=5)
    ax.plot(2 / 3, 1 / 2, "*", color=C.red, ms=15, zorder=5)
    labels = (
        (0, (0.05, -0.08), "start"),
        (1, (0.25, 0.30), "1 step"),
        (100, (0.62, 0.62), "100 steps"),
    )
    for k, where, name in labels:
        ax.annotate(
            name,
            path[k],
            where,
            color=C.ink,
            arrowprops={"arrowstyle": "-", "color": C.gray},
        )
    ax.plot(*path[100], "o", color=C.orange, ms=5)
    ax.text(0.71, 0.42, "minimum", color=C.red)
    ax.set(
        xlabel=r"$\theta_0$",
        ylabel=r"$\theta_1$",
        title="Down the side, then along the valley",
    )
    save(fig, __file__, "02_descent.svg")


def plot_step_size():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharex=True, sharey=True)
    slopes = np.linspace(-0.9, 2.5, 200)
    x = X3[:, 1:]
    cases = (
        (0.05, 8, "Too small: crawls"),
        (0.35, 8, "Large: jumps across"),
        (0.45, 5, "Too large: climbs out"),
    )
    for ax, (alpha, steps, title), colour in zip(
        axes, cases, (C.aqua, C.orange, C.red)
    ):
        ax.plot(
            slopes, [cost(np.array([s]), x, Y3) for s in slopes], color=C.light, lw=3
        )
        path = descend(x, Y3, alpha, steps, (0.0,))[:, 0]
        ax.plot(
            path,
            [cost(np.array([s]), x, Y3) for s in path],
            "o-",
            color=colour,
            lw=1.2,
            ms=5,
        )
        ax.set(xlabel=r"$\theta_1$", title=title, xlim=(-0.95, 2.5), ylim=(0, 6.5))
        ax.text(
            0.5,
            0.9,
            rf"$\alpha={alpha}$",
            transform=ax.transAxes,
            ha="center",
            fontsize=13,
        )
    axes[0].set_ylabel(r"$J(0,\theta_1)$")
    save(fig, __file__, "02_step_size.svg")


def plot_trucks():
    x, y = trucks()
    best = np.linalg.lstsq(x, y, rcond=None)[0]
    path = descend(x, y, 0.01, 1500)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    span = np.array([4.0, 23.0])
    left.scatter(x[:, 1], y, s=22, color=C.blue, alpha=0.7)
    left.plot(span, path[1][0] + path[1][1] * span, color=C.light, label="after 1 step")
    left.plot(
        span, path[-1][0] + path[-1][1] * span, color=C.orange, label="after 1500 steps"
    )
    left.plot(
        span,
        best[0] + best[1] * span,
        color=C.ink,
        ls="--",
        lw=1.2,
        label="exact minimum",
    )
    left.set(
        xlabel="population (10 000s)",
        ylabel="profit (\\$10 000)",
        title="Food trucks in 97 cities",
    )
    left.legend(loc="lower right")
    residual = y - x @ best
    right.scatter(x[:, 1], residual, s=22, color=C.blue, alpha=0.7)
    right.axhline(0, color=C.ink, lw=1.2, ls="--")
    right.set(
        xlabel="population (10 000s)",
        ylabel="residual (\\$10 000)",
        title="What the line leaves over",
    )
    save(fig, __file__, "02_food_trucks.svg")


if __name__ == "__main__":
    use_style()
    plot_cost()
    plot_descent()
    plot_step_size()
    plot_trucks()
