"""Figures for exercise 3, in the style that the notes use (tools/mlviz.py)."""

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


def plot_cost_function(
    cost_history: Sequence[Sequence[float]],
    labels: Sequence[int],
    title: str = "Cost of the ten classifiers",
) -> None:
    """One curve per classifier. The easiest and the hardest digit are highlighted."""
    _, ax = plt.subplots()
    final = [history[-1] for history in cost_history]
    marked = {int(np.argmin(final)): C.blue, int(np.argmax(final)): C.red}
    for i, history in enumerate(cost_history):
        ax.plot(history, color=marked.get(i, C.light), zorder=3 if i in marked else 2)
        if i in marked:
            ax.annotate(f"digit {labels[i]}", (len(history) - 1, history[-1]), (6, 0),
                        textcoords="offset points", va="center", color=marked[i])  # fmt: skip
    ax.set(title=title, xlabel="iteration", ylabel=r"cost $J(\theta)$", ylim=(0, None))
    plt.show()


def plot_weights_as_images(thetas: np.ndarray, labels: Sequence[int]) -> None:
    """The 400 pixel weights of every classifier: red votes for its digit, blue against."""
    fig, axes = plt.subplots(2, 5, figsize=(9, 4.1))
    for ax, theta, label in zip(axes.flat, thetas, labels):
        limit = np.abs(theta[1:]).max()
        _show_image(ax, theta[1:], cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.set_title(f"{label}", loc="center")
    fig.tight_layout()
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


def plot_accuracy(
    values: Sequence[float], curves: dict, title: str, x_label: str
) -> None:
    """Accuracy in percent against ``values`` (logarithmic), one curve per entry of ``curves``."""
    _, ax = plt.subplots()
    for name, accuracies in curves.items():
        ax.plot(values, 100 * np.array(accuracies), "o-", label=name)
    ax.set_xscale("log")
    ax.set(title=title, xlabel=x_label, ylabel="right answers (%)")
    ax.legend()
    plt.show()
