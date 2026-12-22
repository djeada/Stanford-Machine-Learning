"""Figures for exercise 4, in the style that the notes use (tools/mlviz.py)."""

import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import BLUES, DIVERGING, C, use_style

use_style()


def _show_image(ax, pixels, cell_size=20, **options):
    """Draw one row of pixels as an image. MATLAB stores images column by column."""
    ax.imshow(pixels.reshape(cell_size, cell_size, order="F"), **options)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def display_grid_of_rows(
    x: np.ndarray,
    indices: Sequence[int],
    cells_per_row: int = 10,
    captions: Sequence[str] | None = None,
) -> None:
    """Show the chosen rows of ``x`` (pixels only, without the constant) as small images."""
    rows = int(np.ceil(len(indices) / cells_per_row))
    height = 0.8 if captions is None else 1.1
    fig, axes = plt.subplots(
        rows, cells_per_row, figsize=(0.8 * cells_per_row, height * rows), squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for k, (ax, index) in enumerate(zip(axes.flat, indices)):
        ax.axis("on")
        _show_image(ax, x[index], cmap="gray_r", vmin=0, vmax=1)
        if captions is not None:
            ax.set_title(
                captions[k], fontsize=9, fontweight="normal", loc="center", pad=3
            )
    fig.tight_layout(pad=0.4)
    plt.show()


def plot_cost_function(histories: dict, title: str = "Cost during training") -> None:
    """Plot cost against iteration, one curve per entry of ``histories``."""
    _, ax = plt.subplots()
    for name, history in histories.items():
        ax.plot(history, label=name)
    ax.set(title=title, xlabel="iteration", ylabel=r"cost $J(\Theta)$", ylim=(0, None))
    ax.legend()
    plt.show()


def plot_sigmoid_gradient(model) -> None:
    """The sigmoid, its slope, and the slope function fed with the wrong argument."""
    z = np.linspace(-8, 8, 400)
    a = model.sigmoid(z)
    _, ax = plt.subplots()
    ax.plot(z, a, color=C.light, label="$g(z)$")
    ax.plot(z, model.sigmoid_gradient(z), color=C.blue, label="$g'(z)$, the slope")
    ax.plot(
        z,
        model.sigmoid_gradient(a),
        "--",
        color=C.red,
        label="$g'(a)$ with $a=g(z)$, a mistake",
    )
    ax.set(title="The slope of the sigmoid", xlabel="score $z$")
    ax.legend(loc="upper left")
    plt.show()


def plot_hidden_units(theta_1: np.ndarray) -> None:
    """The 400 pixel weights of each hidden unit: red raises its value, blue lowers it."""
    fig, axes = plt.subplots(3, 9, figsize=(9, 3.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, weights in zip(axes.flat, theta_1):
        limit = np.abs(weights[1:]).max()
        _show_image(ax, weights[1:], cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.axis("on")
    fig.tight_layout(pad=0.4)
    plt.show()


def plot_confusion_matrix(counts: np.ndarray, title: str) -> None:
    """The mistakes only: row = digit in the image, column = answer. The diagonal is left out."""
    mistakes = np.where(np.eye(len(counts), dtype=bool), 0, counts)
    _, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.imshow(mistakes, cmap=BLUES)
    for i, j in np.argwhere(mistakes > 0):
        dark = mistakes[i, j] > 0.45 * mistakes.max()
        ax.text(
            j,
            i,
            mistakes[i, j],
            ha="center",
            va="center",
            color="white" if dark else C.ink,
        )
    ax.grid(False)
    ax.set(title=title, xlabel="answer of the model", ylabel="digit in the image")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    plt.show()
