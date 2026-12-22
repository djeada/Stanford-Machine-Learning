"""Figures for exercise 2, in the style that the notes use (tools/mlviz.py)."""

import sys
from pathlib import Path

import algorithms
import matplotlib.pyplot as plt
import numpy as np
from preprocessing import Data, FeatureMapper

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import C, use_style

use_style()


def _scatter_classes(ax, data, label_positive, label_negative):
    ax.scatter(*data.positive[:, 1:3].T, s=30, color=C.blue, label=label_positive)
    ax.scatter(
        *data.negative[:, 1:3].T,
        s=34,
        color=C.orange,
        marker="X",
        lw=0,
        label=label_negative,
    )


def plot_data(
    data: Data,
    title: str = "Training data",
    label_x: str = "x_1",
    label_y: str = "x_2",
    label_positive: str = "positive",
    label_negative: str = "negative",
) -> None:
    """Scatter plot of the two classes. Column 0 of the examples is the constant."""
    _, ax = plt.subplots(figsize=(6.6, 4.8))
    _scatter_classes(ax, data, label_positive, label_negative)
    ax.set(title=title, xlabel=label_x, ylabel=label_y)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def plot_logistic_regression_fit(
    data: Data,
    model: algorithms.LogisticRegression,
    title: str = "Decision boundary",
    label_x: str = "x_1",
    label_y: str = "x_2",
    label_positive: str = "positive",
    label_negative: str = "negative",
) -> None:
    """Left: the data and the straight boundary. Right: the same examples on the sigmoid."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    _scatter_classes(left, data, label_positive, label_negative)
    everyone = np.vstack([data.positive, data.negative])
    domain = np.array([everyone[:, 1].min(), everyone[:, 1].max()])
    left.plot(domain, model.boundary(domain), color=C.ink, label="$h=0.5$")
    left.set(title=title, xlabel=label_x, ylabel=label_y)
    left.set_ylim(everyone[:, 2].min() - 3, everyone[:, 2].max() + 3)

    z = np.linspace(-11, 13, 300)
    right.plot(z, 1 / (1 + np.exp(-z)), color=C.gray, lw=1.5)
    for group, color, marker in [
        (data.positive, C.blue, "o"),
        (data.negative, C.orange, "X"),
    ]:
        right.scatter(group @ model.theta, model.hypothesis_function(group), s=30, color=color,
                      marker=marker, lw=0, alpha=0.75, zorder=3)  # fmt: skip
    right.axvline(0, color=C.ink, lw=1)
    right.set(title="The same examples on the sigmoid", xlabel=r"score $z=\theta^Tx$",
              ylabel=r"probability $h_\theta(x)$")  # fmt: skip
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()


def plot_cost_function(
    histories: dict, title: str = "Cost during the minimization"
) -> None:
    """Plot cost against iteration, one curve per entry of ``histories``."""
    _, ax = plt.subplots()
    for name, history in histories.items():
        ax.plot(history, label=name)
    ax.set(title=title, xlabel="iteration", ylabel=r"cost $J(\theta)$")
    ax.legend()
    plt.show()


def plot_boundary_as_contour(
    data: Data,
    models: dict[str, algorithms.LogisticRegression],
    mapper: FeatureMapper,
    label_x: str = "x_1",
    label_y: str = "x_2",
    label_positive: str = "positive",
    label_negative: str = "negative",
) -> None:
    """One panel per entry of ``models``: the curve where the score of the mapped features is 0."""
    everyone = np.vstack([data.positive, data.negative])[:, 1:3]
    (u_min, v_min), (u_max, v_max) = (
        everyone.min(axis=0) - 0.15,
        everyone.max(axis=0) + 0.15,
    )
    u, v = np.meshgrid(np.linspace(u_min, u_max, 250), np.linspace(v_min, v_max, 250))
    grid = mapper.map(u.ravel(), v.ravel())

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(4 * len(models), 4.6),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, (name, model) in zip(axes[0], models.items()):
        score = (grid @ model.theta).reshape(u.shape)
        ax.contourf(u, v, score > 0, levels=[0.5, 1.5], colors=[C.blue], alpha=0.12)
        ax.contour(u, v, score, levels=[0], colors=[C.ink], linewidths=1.6)
        _scatter_classes(ax, data, label_positive, label_negative)
        ax.set(title=name, xlabel=label_x)
    axes[0, 0].set_ylabel(label_y)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()
