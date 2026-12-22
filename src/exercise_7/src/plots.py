"""Figures for exercise 7, in the style that the notes use (tools/mlviz.py)."""

import sys
from collections.abc import Sequence
from pathlib import Path

import algorithms
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import C, use_style

use_style()

CLUSTER_COLORS = (C.blue, C.orange, C.aqua, C.violet, C.yellow, C.red)


def scatter(x: np.ndarray, title: str = "") -> None:
    """Plot points in the plane."""
    _, ax = plt.subplots()
    ax.plot(*x.T, "o", ms=5, color=C.blue, alpha=0.75)
    ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$")
    plt.show()


def visualize_k_means(x: np.ndarray, models: dict[str, algorithms.KMeans]) -> None:
    """Plot the final clusters and the paths of the centroids, one panel per model."""
    _, axes = plt.subplots(
        1,
        len(models),
        figsize=(max(7.2, 5.2 * len(models)), 4.4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (name, model) in zip(axes[0], models.items()):
        nearest = model.assign(x)
        paths = np.array(model.centroids_history)
        for j, color in zip(range(model.k), CLUSTER_COLORS):
            ax.plot(*x[nearest == j].T, "o", ms=4, color=color, alpha=0.5)
            ax.plot(*paths[:, j].T, "-", lw=1.5, color=C.ink)
            ax.plot(*paths[:-1, j].T, "o", ms=4, color=C.ink)
            ax.plot(*paths[0, j], "o", ms=8, mfc="white", color=C.ink)
            ax.plot(*paths[-1, j], "X", ms=13, color=C.ink, mec="white")
        ax.set(title=name, xlabel="$x_1$")
    axes[0, 0].set_ylabel("$x_2$")
    plt.show()


def plot_distortion(ks: Sequence[int], distortions: Sequence[float]) -> None:
    """Plot the smallest distortion found for each number of clusters."""
    _, ax = plt.subplots()
    ax.plot(ks, distortions, "o-", color=C.blue)
    ax.set(title="The elbow", xlabel="number of clusters $K$", ylabel="distortion $J$")
    ax.set_xticks(ks)
    ax.set_ylim(bottom=0)
    plt.show()


def plot_images(images: dict[str, object]) -> None:
    """Show images (title -> image) side by side."""
    _, axes = plt.subplots(
        1, len(images), figsize=(2.4 * len(images), 2.8), layout="constrained"
    )
    for ax, (title, image) in zip(axes, images.items()):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    plt.show()


def visualize_pca(
    x: np.ndarray, x_recovered: np.ndarray, model: algorithms.Pca
) -> None:
    """Plot the points, their projections onto the first direction, and both directions."""
    _, ax = plt.subplots(figsize=(5.4, 5.4))
    for start, end in zip(x, x_recovered):
        ax.plot(*np.array([start, end]).T, color=C.light, lw=1.2, zorder=1)
    ax.plot(*x.T, "o", ms=6, color=C.blue, label="data")
    ax.plot(*x_recovered.T, "o", ms=5, color=C.orange, label="projection")
    for direction, variance in zip(model.u.T, model.variances):
        ax.annotate(
            "",
            model.mean + 1.5 * np.sqrt(variance) * direction,
            model.mean,
            arrowprops={"arrowstyle": "-|>", "color": C.ink, "lw": 2},
        )
    ax.set(
        title="From two dimensions to one",
        xlabel="$x_1$ (scaled)",
        ylabel="$x_2$ (scaled)",
        aspect="equal",
    )
    ax.legend()
    plt.show()


def plot_retained_variance(shares: np.ndarray, marks: Sequence[int]) -> None:
    """Plot the share of the variance kept against the number of components."""
    _, ax = plt.subplots()
    ax.semilogx(np.arange(1, len(shares) + 1), 100 * shares, color=C.blue)
    for k in marks:
        ax.plot(k, 100 * shares[k - 1], "o", color=C.orange)
        ax.annotate(
            f"$k={k}$: {100 * shares[k - 1]:.1f} %",
            (k, 100 * shares[k - 1]),
            (10, -14),
            textcoords="offset points",
        )
    ax.set(title="What the first $k$ components keep", ylim=(0, 105))
    ax.set(xlabel="$k$ (log scale)", ylabel="variance in percent")
    plt.show()


def display_image_grid(
    groups: dict[str, np.ndarray],
    rows: int = 4,
    cols: int = 4,
    width: int = 32,
    height: int = 32,
) -> None:
    """Show the first rows * cols images of every group (title -> matrix, an image per row)."""
    _, axes = plt.subplots(
        1,
        len(groups),
        figsize=(max(4.4, 3.3 * len(groups)), 3.8 if len(groups) > 1 else 4.6),
        squeeze=False,
    )
    for ax, (title, x) in zip(axes[0], groups.items()):
        tiles = []
        for image in x[: rows * cols]:
            # Stretch every image to its own range of gray, as the course does.
            tile = (image - image.min()) / np.ptp(image)
            tile = tile.reshape(
                width, height
            ).T  # MATLAB stores images column by column
            tiles.append(np.pad(tile, 1, constant_values=1))
        ax.imshow(
            np.block([tiles[r * cols : (r + 1) * cols] for r in range(rows)]),
            cmap="gray",
        )
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
