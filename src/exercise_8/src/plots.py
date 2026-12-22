"""Figures for exercise 8, in the style that the notes use (tools/mlviz.py)."""

import sys
from collections.abc import Sequence
from pathlib import Path

import algorithms
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3] / "tools"))
from mlviz import BLUES, C, use_style

use_style()


def plot_servers(
    x: np.ndarray,
    title: str,
    model: algorithms.GaussianDetector | None = None,
    levels: Sequence[float] = (1e-20, 1e-14, 1e-8, 1e-4, 1e-2),
    limits: Sequence[float] = (0, 30, 0, 30),
) -> None:
    """Plot latency against throughput. With a model, add its lines of equal density.

    Once the model has a threshold, the anomalies are marked.
    """
    _, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot(*x.T, "o", ms=4, color=C.blue, alpha=0.7)
    if model is not None:
        left, right, bottom, top = limits
        grid = np.meshgrid(np.linspace(left, right, 200), np.linspace(bottom, top, 200))
        density = model.density(np.column_stack([axis.ravel() for axis in grid]))
        # Contours of the logarithm are smooth where the density spans many powers of ten.
        log_density = np.log10(density).reshape(grid[0].shape)
        lines = ax.contour(
            *grid,
            log_density,
            np.log10(levels),
            colors=C.gray,
            linewidths=1,
            linestyles="-",
        )
        ax.clabel(lines, fmt=lambda power: f"$10^{{{power:.0f}}}$", fontsize=11)
        if model.epsilon is not None:
            odd = x[model.is_anomaly(x)]
            ax.contour(
                *grid,
                log_density,
                [np.log10(model.epsilon)],
                colors=C.orange,
                linestyles="-",
            )
            ax.plot(*odd.T, "X", ms=10, color=C.red, label=f"{len(odd)} anomalies")
            ax.legend(loc="lower left")
        ax.set(xlim=(left, right), ylim=(bottom, top))
    ax.set(title=title, xlabel="latency (ms)", ylabel="throughput (Mb/s)")
    plt.show()


def plot_densities(
    density: np.ndarray, y: np.ndarray, thresholds: dict[str, float], title: str
) -> None:
    """Show the density of every labelled example on a logarithmic axis, with thresholds."""
    _, ax = plt.subplots(figsize=(8.2, 3.4))
    for row, (label, color, marker) in enumerate(
        ((0, C.blue, "o"), (1, C.red, "X")),
    ):
        shown = density[y == label]
        ax.plot(shown, np.full(len(shown), row), marker, color=color, alpha=0.6)
    for (name, epsilon), color in zip(thresholds.items(), (C.gray, C.orange)):
        ax.axvline(epsilon, color=color, ls="--", label=name)
    ax.set_xscale("log")
    ax.set_yticks([0, 1], ["normal", "anomaly"])
    ax.set(title=title, xlabel="density $p(x)$ (log scale)", ylim=(-0.5, 1.5))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def plot_movie_data(
    y: np.ndarray, r: np.ndarray, movies: int = 300, users: int = 300
) -> None:
    """Show the ratings of the first movies and users. White means no rating."""
    _, ax = plt.subplots(figsize=(6.4, 5))
    shown = np.where(r, y, np.nan)[:movies, :users]
    image = ax.imshow(shown, cmap=BLUES, vmin=1, vmax=5, interpolation="nearest")
    ax.figure.colorbar(image, label="rating", ticks=range(1, 6))
    ax.set(
        title=f"The first {movies} films and {users} users",
        xlabel="user",
        ylabel="film",
    )
    ax.grid(False)
    plt.show()


def plot_prediction_errors(errors: dict[str, float]) -> None:
    """Bars for the root-mean-square error of several methods (name -> error)."""
    _, ax = plt.subplots(figsize=(7.2, 0.5 * len(errors) + 1.2))
    best = min(errors.values())
    colors = [C.orange if error == best else C.blue for error in errors.values()]
    bars = ax.barh(list(errors), list(errors.values()), color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(
        title="Error on ratings held out",
        xlabel="root mean square error (stars)",
        xlim=(0, 1.3),
    )
    plt.show()
