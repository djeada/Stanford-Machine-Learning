"""Figures for slides/08_neural_networks_representation.md.

python slides/resources/08_neural_networks_representation.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style

CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
THETA1 = np.array([[-30.0, 20, 20], [10, -20, -20]])  # AND, NOR
THETA2 = np.array([[-10.0, 20, 20]])  # OR


def layer(a, theta):
    """Activations of the next layer; one example per row of ``a``."""
    return expit(np.column_stack([np.ones(len(a)), a]) @ theta.T)


def corners(ax, points, labels):
    for wanted, color, marker, name in [
        (0, C.blue, "o", "y = 0"),
        (1, C.orange, "s", "y = 1"),
    ]:
        ax.plot(
            *points[labels == wanted].T,
            marker,
            color=color,
            ms=12,
            mec="white",
            label=name,
            zorder=3,
        )


def one_neuron():
    grid = np.linspace(-0.4, 1.4, 200)
    a, b = np.meshgrid(grid, grid)
    points = np.column_stack([a.ravel(), b.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, name, theta in zip(
        axes,
        ["AND", "NOR (neither)", "OR"],
        [THETA1[:1], THETA1[1:], THETA2],
        strict=True,
    ):
        h = layer(points, theta).reshape(a.shape)
        mesh = ax.contourf(a, b, h, levels=np.linspace(0, 1, 11), cmap=BLUES, alpha=0.6)
        ax.contour(a, b, h, levels=[0.5], colors=[C.ink])
        corners(ax, CORNERS, (layer(CORNERS, theta)[:, 0] > 0.5).astype(int))
        ax.set(title=name, xlabel=r"$x_1$", aspect="equal")
        ax.set(xticks=[0, 1], yticks=[0, 1])
    axes[0].set_ylabel(r"$x_2$")
    fig.colorbar(mesh, ax=axes, label=r"output $h$", shrink=0.8, ticks=[0, 0.5, 1])
    save(fig, __file__, "08_one_neuron.svg")


def hidden_plane():
    y = np.array([1, 0, 0, 1])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))
    corners(left, CORNERS, y)
    t = np.array([-0.5, 1.7])
    left.plot(t, 1.5 - t, color=C.violet, label=r"$a_1^{(2)}=0.5$ (AND)")
    left.plot(t, 0.5 - t, color=C.aqua, label=r"$a_2^{(2)}=0.5$ (NOR)")
    left.set(title="What the network receives", xlabel=r"$x_1$", ylabel=r"$x_2$")
    corners(right, layer(CORNERS, THETA1), y)
    right.plot(t, 0.5 - t, color=C.ink, label="output = 0.5")
    right.annotate("(0, 0)", (0, 1), (0.08, 0.98), color=C.gray)
    right.annotate("(1, 1)", (1, 0), (0.93, 0.1), color=C.gray)
    right.annotate("(0, 1) and (1, 0)", (0, 0), (-0.4, -0.2), color=C.gray)
    right.set(
        title="What the output unit receives",
        xlabel=r"$a_1^{(2)}$",
        ylabel=r"$a_2^{(2)}$",
    )
    for ax in (left, right):
        ax.set(xlim=(-0.45, 1.9), ylim=(-0.45, 1.45), xticks=[0, 1], yticks=[0, 1])
        ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    save(fig, __file__, "08_hidden_plane.svg")


def diagram():
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_axis_off()
    place = {
        "x0": (0, 2), "x1": (0, 1), "x2": (0, 0),
        "a0": (2.4, 2), "a1": (2.4, 1), "a2": (2.4, 0),
        "h": (4.6, 1),
    }  # fmt: skip
    names = {
        "x0": "$1$", "x1": "$x_1$", "x2": "$x_2$",
        "a0": "$1$", "a1": "$a_1^{(2)}$", "a2": "$a_2^{(2)}$", "h": "$a_1^{(3)}$",
    }  # fmt: skip
    edges = [(f"x{j}", f"a{i + 1}", THETA1[i, j]) for i in range(2) for j in range(3)]
    edges += [(f"a{j}", "h", THETA2[0, j]) for j in range(3)]
    colors = {"a1": C.violet, "a2": C.aqua, "h": C.orange}
    where = {("x0", "a1"): 0.72, ("x1", "a1"): 0.72, ("x2", "a1"): 0.72}
    for start, end, weight in edges:
        p, q = np.array(place[start]), np.array(place[end])
        ax.plot(*zip(p, q, strict=True), color=colors[end], lw=1.6, zorder=1)
        at = p + where.get((start, end), 0.32 if end == "a2" else 0.5) * (q - p)
        ax.text(
            *at, f"{weight:+.0f}", color=colors[end], ha="center", va="center", zorder=2,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )  # fmt: skip
    for key, (px, py) in place.items():
        ax.scatter(
            px,
            py,
            s=1100,
            color="white",
            edgecolor=colors.get(key, C.gray),
            lw=2,
            zorder=3,
        )
        ax.text(px, py, names[key], ha="center", va="center", fontsize=13, zorder=4)
    ax.text(5.0, 1, "$h_\\Theta(x)$", va="center", fontsize=13)
    for px, text in [
        (0, "layer 1"),
        (2.4, "layer 2 (hidden)"),
        (4.6, "layer 3 (output)"),
    ]:
        ax.text(px, -0.62, text, ha="center", color=C.gray)
    for px, py, text in [(2.4, 1.38, "AND"), (2.4, -0.36, "NOR"), (4.6, 1.36, "OR")]:
        ax.text(px, py, text, ha="center", color=C.gray, fontsize=10)
    ax.set(xlim=(-0.4, 5.7), ylim=(-0.75, 2.4))
    save(fig, __file__, "08_xnor_network.svg")


def digits():
    folder = ROOT / "src/exercise_3/data"
    X = loadmat(folder / "data.mat")["X"]
    weights = loadmat(folder / "weights.mat")
    hidden = layer(X, weights["Theta1"])
    output = np.roll(
        layer(hidden, weights["Theta2"]), 1, axis=1
    )  # column k is now digit k
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), width_ratios=[1, 1, 2.2])
    for row, i in zip(axes, [2500, 844], strict=True):
        row[0].imshow(X[i].reshape(20, 20).T, cmap="gray_r")
        row[1].imshow(hidden[i].reshape(5, 5), cmap=BLUES, vmin=0, vmax=1)
        best = output[i].argmax()
        row[2].bar(
            range(10),
            output[i],
            color=[C.orange if k == best else C.blue for k in range(10)],
        )
        row[2].set(xticks=range(10), ylim=(0, 1), ylabel="output")
        for ax in row[:2]:
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
        print(i, "outputs", output[i].round(3))
    axes[0, 0].set_title("400 pixels")
    axes[0, 1].set_title("25 hidden units")
    axes[0, 2].set_title("10 output units")
    axes[1, 2].set_xlabel("digit")
    fig.tight_layout()
    save(fig, __file__, "08_digits.svg")


if __name__ == "__main__":
    use_style()
    one_neuron()
    hidden_plane()
    diagram()
    digits()
