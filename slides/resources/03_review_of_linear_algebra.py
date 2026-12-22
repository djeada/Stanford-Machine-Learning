"""Figures for the linear algebra review: products, order, projection, near-parallel lines."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style

HOUSES = np.array([[1, 2104], [1, 1416], [1, 1534], [1, 852]])
RULES = np.array([[-40, 200, -150], [0.25, 0.1, 0.4]])
STRETCH = np.array([[2, 0], [0, 1]])
TURN = np.array([[0, -1], [1, 0]])
FLAG = np.array([[0, 0], [0, 2], [1.2, 2], [1.2, 1.5], [0.4, 1.5], [0.4, 0], [0, 0]]).T


def draw_matrix(ax, values, left, title, row=None, column=None):
    """Draw a table of numbers with one row and one column highlighted."""
    rows, columns = values.shape
    top = 2 + rows / 2
    for i in range(rows):
        for j in range(columns):
            hit = (row is None or i == row) and (column is None or j == column)
            chosen = hit and (row is not None or column is not None)
            face = "#fde3d6" if chosen else "#f4f8fd"
            ax.add_patch(
                Rectangle(
                    (left + j, top - i - 1),
                    1,
                    1,
                    facecolor=face,
                    edgecolor="white",
                    lw=2,
                )
            )
            ax.text(
                left + j + 0.5,
                top - i - 0.5,
                f"{values[i, j]:g}",
                ha="center",
                va="center",
            )
    ax.text(left + columns / 2, top + 0.25, title, ha="center", color=C.gray)
    return left + columns


def plot_product():
    fig, ax = plt.subplots(figsize=(11, 3.9))
    end = draw_matrix(ax, HOUSES, 0, "$X$: 4 houses\n$4\\times 2$", row=1)
    ax.text(end + 0.5, 2, r"$\times$", ha="center", va="center", fontsize=18)
    end = draw_matrix(ax, RULES, end + 1, "$\\Theta$: 3 rules\n$2\\times 3$", column=2)
    ax.text(end + 0.5, 2, "$=$", ha="center", va="center", fontsize=18)
    draw_matrix(
        ax, HOUSES @ RULES, end + 1, "prices ($1000)\n$4\\times 3$", row=1, column=2
    )
    ax.text(
        5,
        -0.55,
        r"house 2, rule 3:   $1\cdot(-150)+1416\cdot 0.4=416.4$",
        ha="center",
        color=C.orange,
        fontsize=13,
    )
    ax.set(xlim=(-0.1, 10.1), ylim=(-0.9, 5.2), aspect="equal")
    ax.axis("off")
    save(fig, __file__, "03_matrix_product.svg")


def plot_order():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    cases = (
        (np.eye(2), "The original", C.blue),
        (TURN @ STRETCH, "$AB$: stretch, then turn", C.orange),
        (STRETCH @ TURN, "$BA$: turn, then stretch", C.violet),
    )
    for ax, (matrix, title, colour) in zip(axes, cases):
        ax.add_patch(
            Polygon(
                (matrix @ FLAG).T, facecolor=colour, alpha=0.55, edgecolor=colour, lw=2
            )
        )
        ax.axhline(0, color=C.gray, lw=0.8)
        ax.axvline(0, color=C.gray, lw=0.8)
        ax.set(
            title=title,
            xlim=(-4.4, 2.6),
            ylim=(-0.5, 2.9),
            aspect="equal",
            xlabel="$x_1$",
        )
    axes[0].set_ylabel("$x_2$")
    save(fig, __file__, "03_order_matters.svg")


def plot_projection():
    """Draw the plane of the columns of X, turned so that the fit points to the right."""
    ones, x, y = np.ones(3), np.array([1.0, 2, 3]), np.array([1.0, 2, 2])
    fit = 2 / 3 * ones + x / 2
    along = fit / np.linalg.norm(fit)
    up = np.array([-1.0, 2.0, -1.0]) / np.sqrt(6)
    depth = np.cross(up, along)
    tilt = np.radians(48)

    def view(v):
        return np.array(
            [
                v @ along + 0.5 * v @ depth,
                v @ up * np.cos(tilt) + v @ depth * np.sin(tilt),
            ]
        )

    fig, ax = plt.subplots(figsize=(9, 4.2))
    corners = [
        a * along + b * depth for a, b in ((-0.2, -1), (4, -1), (4, 1), (-0.2, 1))
    ]
    ax.add_patch(Polygon([view(c) for c in corners], facecolor=C.aqua, alpha=0.15))
    arrows = (
        (ones, C.aqua, "column of ones (1, 1, 1)", (-1.75, 0.03)),
        (x, C.aqua, "column $x$ = (1, 2, 3)", (-0.75, -0.22)),
        (fit, C.orange, r"$X\theta$", (0.06, -0.04)),
        (y, C.blue, "$y$ = (1, 2, 2)", (0.05, 0.1)),
    )
    for vector, colour, name, shift in arrows:
        tip = view(vector)
        ax.annotate(
            "",
            tip,
            (0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": colour,
                "lw": 2.2,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.text(*(tip + shift), name, color=colour, fontsize=12)
    ax.plot(*np.c_[view(fit), view(y)], color=C.red, lw=2.5)
    ax.text(
        view(y)[0] + 0.1,
        view(y)[1] - 0.1,
        "residual, perpendicular to the plane",
        color=C.red,
    )
    ax.text(0.0, -0.5, r"all vectors $X\theta$", color=C.aqua, fontsize=12)
    ax.set(xlim=(-0.3, 5.4), ylim=(-0.75, 0.85), aspect="equal")
    ax.axis("off")
    save(fig, __file__, "03_projection.svg")


def plot_sensitivity():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    x = np.linspace(-0.5, 2.5, 50)
    cases = (
        ((1, -1), 0.0, "Lines that cross clearly"),
        ((1, 1.01), 2.01, "Lines that are nearly parallel"),
    )
    for ax, (row, right_side, title) in zip(axes, cases):
        a = np.array([[1, 1], row])
        ax.plot(x, 2 - x, color=C.gray, label="first equation")
        for b, colour, name in (
            (right_side, C.blue, "second equation"),
            (right_side + 0.01, C.orange, "right side + 0.01"),
        ):
            ax.plot(
                x,
                (b - row[0] * x) / row[1],
                color=colour,
                ls="-" if b == right_side else "--",
                lw=1.8,
                label=name,
            )
            ax.plot(
                *np.linalg.solve(a, [2, b]),
                "o",
                color=colour,
                ms=10,
                zorder=4,
                alpha=0.8,
            )
        ax.set(title=title, xlabel="$x_1$", ylim=(-0.5, 2.7))
    axes[0].set_ylabel("$x_2$")
    axes[0].legend(loc="upper center", fontsize=9.5)
    save(fig, __file__, "03_sensitivity.svg")


if __name__ == "__main__":
    use_style()
    plot_product()
    plot_order()
    plot_projection()
    plot_sensitivity()
