"""Figures for regression with several variables: scaling, step size, bedrooms, polynomials."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style

FLATS = np.array([[1.0, 10.0], [2.0, 10.0], [1.0, 20.0], [2.0, 20.0]])
FLAT_PRICES = np.array([10.0, 12.0, 15.0, 17.0])


def houses():
    """Size (sq ft) and bedrooms, and price in $1000, of the 47 houses from exercise 1."""
    data = np.loadtxt(ROOT / "src/exercise_1/data/data2.txt", delimiter=",")
    return data[:, :2], data[:, 2] / 1000


def standardize(x):
    return (x - x.mean(0)) / x.std(0)


def with_ones(x):
    return np.c_[np.ones(len(x)), x]


def least_squares(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def descend(x, y, alpha, steps):
    """Parameter vectors visited by gradient descent from zero."""
    path = [np.zeros(x.shape[1])]
    for _ in range(steps):
        path.append(path[-1] - alpha * x.T @ (x @ path[-1] - y) / len(y))
    return np.array(path)


def costs(path, x, y):
    return ((path @ x.T - y) ** 2).mean(1) / 2


def polynomial(x, degree):
    """Columns 1, t, ..., t^degree with x mapped to t in [-1, 1]."""
    t = 2 * (x - 852) / (4478 - 852) - 1
    return np.vander(t, degree + 1, increasing=True)


def loo_rmse(design, y):
    """Root mean square error when each house is predicted from the other 46."""
    misses = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        misses.append(y[i] - design[i] @ least_squares(design[keep], y[keep]))
    return np.sqrt(np.mean(np.square(misses)))


def plot_scaling():
    y = FLAT_PRICES - FLAT_PRICES.mean()
    raw = FLATS - FLATS.mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    cases = (
        (
            raw,
            0.075,
            60,
            "Raw units, $\\alpha=0.075$, 60 steps",
            (2.0, 0.5),
            (-0.4, 4.4, -1.4, 2.4),
        ),
        (
            standardize(FLATS),
            0.5,
            10,
            "Standardized, $\\alpha=0.5$, 10 steps",
            (1.0, 2.5),
            (-1.2, 3.6, -0.2, 3.6),
        ),
    )
    for ax, (x, alpha, steps, title, best, box) in zip(axes, cases):
        path = descend(x, y, alpha, steps)
        a, b = np.meshgrid(np.linspace(*box[:2], 200), np.linspace(*box[2:], 200))
        j = costs(np.c_[a.ravel(), b.ravel()], x, y).reshape(a.shape)
        ax.contour(
            a,
            b,
            j,
            levels=[0.02, 0.1, 0.3, 0.7, 1.4, 2.6, 5, 10],
            cmap=BLUES,
            linewidths=1.1,
        )
        ax.plot(*path.T, "o-", color=C.orange, ms=3.5, lw=1.1)
        ax.plot(*best, "*", color=C.red, ms=15, zorder=5)
        ax.set(title=title, xlabel=r"$\theta_1$", aspect="equal")
    axes[0].set_ylabel(r"$\theta_2$")
    save(fig, __file__, "04_feature_scaling.svg")


def plot_learning_rate():
    x, y = houses()
    z = with_ones(standardize(x))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cases = (
        (0.01, C.light),
        (0.03, C.aqua),
        (0.1, C.violet),
        (0.3, C.blue),
        (1.0, C.ink),
        (1.35, C.red),
    )
    for alpha, colour in cases:
        ax.semilogy(
            costs(descend(z, y, alpha, 60), z, y),
            color=colour,
            label=rf"$\alpha={alpha:g}$",
        )
    ax.set(
        xlabel="number of iterations",
        ylabel=r"$J(\theta)$",
        ylim=(1.5e3, 3e5),
        xlim=(0, 60),
        title="The same problem, six learning rates",
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, __file__, "04_learning_rate.svg")


def plot_bedrooms():
    x, y = houses()
    size, beds = with_ones(x[:, 0]), x[:, 1]
    beds_left = beds - size @ least_squares(size, beds)
    price_left = y - size @ least_squares(size, y)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    slope, start = np.polyfit(beds, y, 1)
    left.scatter(beds, y, color=C.blue, s=28, alpha=0.7)
    span = np.array([0.8, 5.2])
    left.plot(span, start + slope * span, color=C.orange)
    left.set(
        xlabel="bedrooms",
        ylabel="price ($1000)",
        title=f"Alone: +{slope:.0f} per bedroom",
    )
    slope = np.polyfit(beds_left, price_left, 1)[0]
    right.scatter(beds_left, price_left, color=C.blue, s=28, alpha=0.7)
    span = np.array([-2.3, 1.5])
    right.plot(span, slope * span, color=C.orange)
    right.set(
        xlabel="bedrooms, minus what the size predicts",
        ylabel="price, minus what the size predicts",
        title=f"At the same size: \N{MINUS SIGN}{abs(slope):.1f} per bedroom",
    )
    save(fig, __file__, "04_bedrooms.svg")


def plot_polynomials():
    x, y = houses()
    size = x[:, 0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3))
    s = np.linspace(852, 4478, 400)
    left.scatter(size, y, color=C.blue, s=24, alpha=0.7)
    for degree, colour in ((1, C.orange), (2, C.aqua), (8, C.violet)):
        curve = polynomial(s, degree) @ least_squares(polynomial(size, degree), y)
        left.plot(s, curve, color=colour, label=f"degree {degree}")
    left.set(
        xlabel="size (square feet)",
        ylabel="price ($1000)",
        ylim=(100, 900),
        title="Three models for the same houses",
    )
    left.legend(loc="upper left")
    degrees = range(1, 9)
    designs = [polynomial(size, d) for d in degrees]
    fit = [np.sqrt(np.mean((y - p @ least_squares(p, y)) ** 2)) for p in designs]
    right.semilogy(degrees, fit, "o-", color=C.gray, label="houses used for the fit")
    right.semilogy(
        degrees,
        [loo_rmse(p, y) for p in designs],
        "o-",
        color=C.red,
        label="house left out",
    )
    right.set(
        xlabel="degree",
        ylabel="root mean square error ($1000)",
        title="A better fit need not predict better",
    )
    right.set_yticks([60, 100, 200, 500], ["60", "100", "200", "500"])
    right.minorticks_off()
    right.legend(loc="upper left")
    save(fig, __file__, "04_polynomials.svg")


if __name__ == "__main__":
    use_style()
    plot_scaling()
    plot_learning_rate()
    plot_bedrooms()
    plot_polynomials()
