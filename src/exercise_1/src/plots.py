"""Figures for exercise 1, in the style that the notes use (tools/mlviz.py)."""

import sys
from collections.abc import Sequence
from pathlib import Path

import algorithms
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import BLUES, C, use_style

use_style()


def scatter(
    x: np.ndarray, y: np.ndarray, title: str, x_label: str = "x", y_label: str = "y"
) -> None:
    """Plot one feature against the target."""
    _, ax = plt.subplots()
    ax.scatter(x, y, s=28, color=C.blue, alpha=0.75)
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    plt.show()


def plot_regression_fit(
    x: np.ndarray,
    y: np.ndarray,
    models: dict[str, algorithms.LinearRegressionBase],
    title: str = "Data and fitted line",
    x_label: str = "x",
    y_label: str = "y",
) -> None:
    """Plot the data with one line per entry of ``models`` (name -> fitted model)."""
    _, ax = plt.subplots()
    ax.scatter(x[:, 1], y, s=28, color=C.blue, alpha=0.6, label="data")
    ends = np.array([x[:, 1].min(), x[:, 1].max()])
    design = np.column_stack([np.ones(2), ends])
    for (name, model), color, style in zip(
        models.items(), [C.orange, C.aqua], ["-", "--"]
    ):
        ax.plot(
            ends, model.predict(design), style, color=color, label=f"{name}: {model}"
        )
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.legend()
    plt.show()


def plot_cost_function(
    histories: dict[str, Sequence[float]],
    title: str = "Cost during gradient descent",
    log: bool = False,
) -> None:
    """Plot cost against iteration, one curve per entry of ``histories``."""
    _, ax = plt.subplots()
    for name, history in histories.items():
        ax.plot(history, label=name)
    if log:
        ax.set_yscale("log")
    ax.set(title=title, xlabel="iteration", ylabel=r"cost $J(\theta)$")
    if len(histories) > 1:
        ax.legend()
    plt.show()


def _cost_grid(x, y, theta_0, theta_1):
    """J for every pair of parameters; row index = theta_1, column index = theta_0."""
    thetas = np.stack(np.meshgrid(theta_0, theta_1), axis=-1)
    errors = thetas @ x.T - y
    return (errors**2).mean(axis=-1) / 2


def plot_cost_function_3d(
    model: algorithms.LinearRegressionGD,
    x: np.ndarray,
    y: np.ndarray,
    title: str = "The cost over both parameters",
) -> None:
    """Show J as a surface, and the same valley from above with the path of the descent."""
    theta_0, theta_1 = np.linspace(-10, 10, 81), np.linspace(-1, 4, 81)
    costs = _cost_grid(x, y, theta_0, theta_1)
    path = np.array(model.theta_history)

    fig = plt.figure(figsize=(11, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(*np.meshgrid(theta_0, theta_1), costs, cmap=BLUES, alpha=0.85)
    ax.view_init(elev=28, azim=-125)
    ax.set(title=title, xlabel=r"$\theta_0$", ylabel=r"$\theta_1$")
    ax.text2D(0.02, 0.86, r"height: $J(\theta)$", transform=ax.transAxes, color=C.gray)

    ax = fig.add_subplot(1, 2, 2)
    ax.contour(
        theta_0,
        theta_1,
        costs,
        levels=np.geomspace(4.6, 600, 16),
        cmap=BLUES,
        norm=LogNorm(1, 600),
    )
    ax.plot(*path.T, color=C.orange, label=f"{len(path) - 1} steps")
    ax.plot(*path[0], "o", color=C.orange, mfc="white", label="start")
    ax.plot(*path[-1], "o", color=C.orange, label="end")
    ax.plot(
        *np.linalg.lstsq(x, y, rcond=None)[0],
        "x",
        color=C.ink,
        mew=2,
        label="exact minimum",
    )
    ax.set(title="Seen from above", xlabel=r"$\theta_0$", ylabel=r"$\theta_1$")
    ax.legend(loc="upper right", frameon=True, framealpha=1, edgecolor="white")
    fig.tight_layout()
    plt.show()


def plot_histogram(x: np.ndarray, names: Sequence[str], title: str = "") -> None:
    """Histograms of all columns of ``x`` on one shared axis, to compare their scales."""
    _, ax = plt.subplots()
    for column, name, color in zip(x.T, names, [C.blue, C.orange, C.aqua]):
        ax.hist(column, bins=12, color=color, alpha=0.6, label=name)
    ax.set(title=title, xlabel="value", ylabel="number of houses")
    ax.legend()
    plt.show()
