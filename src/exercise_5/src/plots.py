"""Figures for exercise 5, in the style that the notes use (tools/mlviz.py)."""

import sys
from collections.abc import Sequence
from pathlib import Path

import algorithms
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import C, use_style

use_style()

X_LABEL = "change of water level $x$"
Y_LABEL = "water flowing out $y$"


def plot_data(sets: dict[str, tuple[np.ndarray, np.ndarray]], title: str) -> None:
    """Plot one or more data sets, given as name -> (x, y)."""
    _, ax = plt.subplots()
    for (name, (x, y)), marker, color in zip(
        sets.items(), "os^", (C.blue, C.gray, C.violet)
    ):
        filled = color if marker == "o" else "none"
        ax.plot(x[:, 1], y, marker, color=color, mfc=filled, label=f"{name} ({len(y)})")
    ax.set(title=title, xlabel=X_LABEL, ylabel=Y_LABEL)
    ax.legend()
    plt.show()


def plot_regression_fit(
    x: np.ndarray,
    y: np.ndarray,
    models: dict[str, algorithms.LinearRegression],
    title: str = "",
    x_min: float = -60,
    x_max: float = 50,
    y_limits: tuple[float, float] = (-20, 65),
) -> None:
    """Plot the data and the fitted models (name -> model), one panel for each model."""
    _, axes = plt.subplots(
        1,
        len(models),
        figsize=(max(7.2, 3.9 * len(models)), 4.2),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    q = np.linspace(x_min, x_max, 400)
    for ax, (name, model) in zip(axes[0], models.items()):
        ax.plot(q, model.predict(np.column_stack([np.ones(len(q)), q])), color=C.orange)
        ax.plot(x[:, 1], y, "o", color=C.blue)
        ax.set(title=name, xlabel=X_LABEL, ylim=y_limits)
    axes[0, 0].set_ylabel(Y_LABEL)
    if title:
        axes[0, 0].figure.suptitle(title)
    plt.show()


def plot_learning_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], y_max: float = 150
) -> None:
    """Plot (training errors, validation errors) against the number of examples."""
    _, axes = plt.subplots(
        1,
        len(curves),
        figsize=(max(7.2, 3.9 * len(curves)), 4.2),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (name, (train, validation)) in zip(axes[0], curves.items()):
        sizes = np.arange(1, len(train) + 1)
        ax.plot(sizes, train, "o-", ms=4, color=C.blue, label="training")
        ax.plot(sizes, validation, "o-", ms=4, color=C.orange, label="validation")
        ax.set(title=name, xlabel="training examples $m$", ylim=(-3, y_max))
        ax.set_xticks(range(2, len(train) + 1, 2))
    axes[0, 0].set_ylabel("error")
    axes[0, 0].legend()
    plt.show()


def plot_validation_curve(
    lambdas: Sequence[float], train: np.ndarray, validation: np.ndarray, title: str
) -> None:
    """Plot both errors against lambda. The axis is linear near 0, to show lambda = 0 too."""
    _, ax = plt.subplots()
    ax.plot(lambdas, train, "o-", ms=5, color=C.blue, label="training")
    ax.plot(lambdas, validation, "o-", ms=5, color=C.orange, label="validation")
    best = int(np.argmin(validation))
    ax.plot(lambdas[best], validation[best], "o", ms=14, mfc="none", color=C.ink)
    ax.set_xscale("symlog", linthresh=min(v for v in lambdas if v > 0), linscale=0.5)
    ax.set_yscale("log")
    ax.set(title=title, xlabel="λ (log scale)", ylabel="error (log scale)")
    ax.legend()
    plt.show()
