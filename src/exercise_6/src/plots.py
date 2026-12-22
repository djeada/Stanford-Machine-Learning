"""Figures for exercise 6, in the style that the notes use (tools/mlviz.py)."""

import sys
from collections.abc import Sequence
from pathlib import Path

import algorithms
import matplotlib.pyplot as plt
import numpy as np
import preprocessing

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import BLUES, C, use_style

use_style()


def _scatter(ax, data: preprocessing.ClassifiedData, size: float = 36) -> None:
    ax.scatter(*data.negative.T, s=size, color=C.blue, lw=0, zorder=3, label="$y=0$")
    ax.scatter(
        *data.positive.T,
        s=1.3 * size,
        color=C.orange,
        marker="X",
        lw=0,
        zorder=3,
        label="$y=1$",
    )
    ax.set_xlabel("$x_1$")


def plot_data(
    data: preprocessing.ClassifiedData, title: str = "", size: float = 36
) -> None:
    """Plot the examples of both classes."""
    _, ax = plt.subplots(figsize=(6.4, 4.4))
    _scatter(ax, data, size)
    ax.set(title=title, ylabel="$x_2$")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def plot_streets(
    data: preprocessing.ClassifiedData, models: dict[str, algorithms.LinearSvm]
) -> None:
    """Plot boundary, street and support vectors of linear models (name -> fitted model)."""
    _, axes = plt.subplots(
        1,
        len(models),
        figsize=(4.2 * len(models), 4.2),
        sharey=True,
        layout="constrained",
    )
    x = np.vstack([data.positive, data.negative])
    (left, bottom), (right, top) = x.min(axis=0) - 0.3, x.max(axis=0) + 0.3
    grid = np.meshgrid(np.linspace(left, right, 200), np.linspace(bottom, top, 200))
    points = np.column_stack([axis.ravel() for axis in grid])
    for ax, (name, model) in zip(axes, models.items()):
        score = model.score(points).reshape(grid[0].shape)
        ax.contour(
            *grid,
            score,
            [-1, 0, 1],
            colors=[C.gray, C.ink, C.gray],
            linestyles=["--", "-", "--"],
        )
        _scatter(ax, data)
        ax.scatter(
            *model.model.support_vectors_.T,
            s=120,
            facecolors="none",
            edgecolors=C.ink,
            zorder=4,
        )
        ax.set_title(name)
    axes[0].set_ylabel("$x_2$")
    plt.show()


def plot_boundaries(
    data: preprocessing.ClassifiedData, models: dict[str, algorithms.SvmClassifier]
) -> None:
    """Shade the region in which each model (name -> fitted model) predicts 1."""
    _, axes = plt.subplots(
        1,
        len(models),
        figsize=(max(6.4, 4.2 * len(models)), 4.4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    x = np.vstack([data.positive, data.negative])
    (left, bottom), (right, top) = x.min(axis=0) - 0.03, x.max(axis=0) + 0.03
    grid = np.meshgrid(np.linspace(left, right, 250), np.linspace(bottom, top, 250))
    points = np.column_stack([axis.ravel() for axis in grid])
    for ax, (name, model) in zip(axes[0], models.items()):
        score = model.score(points).reshape(grid[0].shape)
        ax.contourf(*grid, score, [0, np.inf], colors=[C.orange], alpha=0.2)
        ax.contour(*grid, score, [0], colors=[C.ink], linewidths=1.5)
        _scatter(ax, data, 14)
        ax.set_title(name)
    axes[0, 0].set_ylabel("$x_2$")
    plt.show()


def plot_error_table(
    errors: np.ndarray, possible_c: Sequence[float], possible_sigma: Sequence[float]
) -> None:
    """Show the validation error of every pair (C, sigma) in percent."""
    _, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.imshow(100 * errors, cmap=BLUES, aspect="auto")
    for (row, column), error in np.ndenumerate(errors):
        color = "white" if error > 0.6 * errors.max() else C.ink
        bold = "bold" if error == errors.min() else "normal"
        ax.text(
            column,
            row,
            f"{100 * error:.1f}",
            ha="center",
            va="center",
            color=color,
            weight=bold,
        )
    ax.set_xticks(range(len(possible_sigma)), [f"{v:g}" for v in possible_sigma])
    ax.set_yticks(range(len(possible_c)), [f"{v:g}" for v in possible_c])
    ax.set(title="Validation error in percent", xlabel=r"$\sigma$", ylabel="$C$")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    plt.show()


def plot_word_weights(
    vocabulary: Sequence[str], weights: np.ndarray, n: int = 10
) -> None:
    """Bars for the n smallest and the n largest weights."""
    order = np.argsort(weights)
    shown = np.r_[order[:n], order[-n:]]
    _, ax = plt.subplots(figsize=(7.2, 5.4))
    colors = [C.orange if weights[i] > 0 else C.blue for i in shown]
    ax.barh(range(2 * n), weights[shown], color=colors)
    ax.set_yticks(range(2 * n), [vocabulary[i] for i in shown])
    ax.axvline(0, color=C.gray, lw=1)
    ax.set(
        title="Words that speak for spam and against it", xlabel=r"weight $\theta_j$"
    )
    ax.grid(axis="y", visible=False)
    plt.show()
