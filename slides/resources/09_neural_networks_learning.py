"""Figures for slides/09_neural_networks_learning.md (takes about a minute).

python slides/resources/09_neural_networks_learning.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style


def ones(a):
    return np.column_stack([np.ones(len(a)), a])


def unpack(v, hidden, inputs):
    k = hidden * (inputs + 1)
    return v[:k].reshape(hidden, inputs + 1), v[k:].reshape(-1, hidden + 1)


def cost_gradient(v, X, Y, lam, hidden, mistake=False):
    """Cost and gradient by backpropagation; ``mistake`` uses g'(a) instead of g'(z)."""
    m = len(X)
    Theta1, Theta2 = unpack(v, hidden, X.shape[1])
    a1 = ones(X)
    z2 = a1 @ Theta1.T
    a2 = ones(expit(z2))
    z3 = a2 @ Theta2.T
    penalty = np.sum(Theta1[:, 1:] ** 2) + np.sum(Theta2[:, 1:] ** 2)
    cost = np.sum(np.logaddexp(0, z3) - Y * z3) / m + lam * penalty / (2 * m)
    delta3 = expit(z3) - Y
    s = expit(expit(z2)) if mistake else expit(z2)
    delta2 = delta3 @ Theta2[:, 1:] * s * (1 - s)
    G1, G2 = delta2.T @ a1 / m, delta3.T @ a2 / m
    G1[:, 1:] += lam / m * Theta1[:, 1:]
    G2[:, 1:] += lam / m * Theta2[:, 1:]
    return cost, np.r_[G1.ravel(), G2.ravel()]


HAND = np.array([0.0, 1, -1, 1, -1, 0.5, 0, 2, -1])
HAND_X, HAND_Y = np.array([[1.0, 2.0]]), np.array([[1.0]])


def hand_network():
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.set_axis_off()
    nodes = {
        (0, 2): "$1$", (0, 1): "$1$", (0, 0): "$2$",
        (3, 2): "$1$", (3, 1): "0.269", (3, 0): "0.731", (6, 1): "0.452",
    }  # fmt: skip
    edges = [
        ((0, 2), (3, 1), "0", 0.7), ((0, 1), (3, 1), "1", 0.7), ((0, 0), (3, 1), "−1", 0.7),
        ((0, 2), (3, 0), "1", 0.3), ((0, 1), (3, 0), "−1", 0.3), ((0, 0), (3, 0), "0.5", 0.3),
        ((3, 2), (6, 1), "0", 0.5), ((3, 1), (6, 1), "2", 0.5), ((3, 0), (6, 1), "−1", 0.5),
    ]  # fmt: skip
    for p, q, text, t in edges:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=C.light, lw=1.6, zorder=1)
        ax.text(
            p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), text, ha="center", va="center",
            color=C.gray, bbox={"fc": "white", "ec": "none", "pad": 1}, zorder=2,
        )  # fmt: skip
    for (px, py), text in nodes.items():
        ax.scatter(px, py, s=1700, color="white", edgecolor=C.blue, lw=2, zorder=3)
        ax.text(px, py, text, ha="center", va="center", color=C.blue, zorder=4)
    for px, py, text in [
        (3, 1.31, r"$\delta_1^{(2)}=-0.216$"),
        (3, -0.4, r"$\delta_2^{(2)}=+0.108$"),
        (6, 1.31, r"$\delta_1^{(3)}=-0.548$"),
    ]:
        ax.text(px, py, text, ha="center", color=C.red, fontsize=12)
    ax.text(6.55, 1, "target $y=1$", va="center", color=C.gray)
    for start, end, y, color, text in [
        (0.2, 5.8, 2.5, C.blue, "forward: activations"),
        (5.8, 0.2, -0.7, C.red, "backward: errors"),
    ]:
        ax.annotate(
            "", (end, y), (start, y), arrowprops={"arrowstyle": "->", "color": color}
        )
        ax.text(3, y + 0.07, text, ha="center", color=color)
    ax.set(xlim=(-0.4, 7.7), ylim=(-0.8, 2.75))
    save(fig, __file__, "09_hand_network.svg")


def gradient_check():
    steps = np.logspace(-10, 0, 41)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))

    def cost(v):
        return cost_gradient(v, HAND_X, HAND_Y, 0, 2)[0]

    for mistake, color, label in [
        (False, C.aqua, "right gradient"),
        (True, C.red, "$g'(a)$ for $g'(z)$"),
    ]:
        exact = cost_gradient(HAND, HAND_X, HAND_Y, 0, 2, mistake)[1]
        errors = []
        for e in steps:
            numerical = np.array(
                [(cost(HAND + e * u) - cost(HAND - e * u)) / (2 * e) for u in np.eye(9)]
            )
            errors.append(
                np.linalg.norm(exact - numerical)
                / (np.linalg.norm(exact) + np.linalg.norm(numerical))
            )
        ax.loglog(steps, errors, "o-", ms=4, color=color, label=label)
        print(
            label,
            {
                f"{e:.0e}": f"{r:.1e}"
                for e, r in zip(steps[::4], errors[::4], strict=True)
            },
        )
    ax.text(3e-10, 6e-10, "rounding", color=C.gray)
    ax.text(3e-3, 1e-7, r"error $\propto\varepsilon^2$", color=C.gray)
    ax.set(
        title="Backpropagation against central differences",
        xlabel=r"step $\varepsilon$",
        ylabel="relative difference",
    )
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.68))
    save(fig, __file__, "09_gradient_check.svg")


def xor_starts():
    X = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0.0, 1, 1, 0])
    runs = []
    for seed in range(200):
        start = np.random.default_rng(seed).normal(size=9)
        runs.append(
            minimize(
                cost_gradient, start, args=(X, y[:, None], 0.004, 2), jac=True,
                method="BFGS", options={"gtol": 1e-8, "maxiter": 2000},
            )
        )  # fmt: skip
    costs = np.array([r.fun for r in runs])
    print("XOR costs", *np.unique(costs.round(3), return_counts=True))
    grid = np.linspace(-0.3, 1.3, 150)
    a, b = np.meshgrid(grid, grid)
    points = np.column_stack([a.ravel(), b.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), width_ratios=[1.25, 1, 1.2])
    axes[0].hist(costs, bins=np.arange(0.1, 0.75, 0.02), color=C.blue)
    axes[0].set(
        title="200 random starts",
        xlabel=r"final cost $J(\Theta)$",
        ylabel="number of runs",
    )
    good, bad = runs[costs.argmin()], runs[np.argmin(np.abs(costs - 0.446))]
    for ax, run, name in zip(
        axes[1:], [good, bad], ["Lowest valley", "Stuck"], strict=True
    ):
        Theta1, Theta2 = unpack(run.x, 2, 2)
        h = expit(ones(expit(ones(points) @ Theta1.T)) @ Theta2.T).reshape(a.shape)
        mesh = ax.contourf(a, b, h, levels=np.linspace(0, 1, 11), cmap=BLUES, alpha=0.6)
        ax.contour(a, b, h, levels=[0.5], colors=[C.ink])
        ax.plot(*X[y == 0].T, "o", color=C.blue, ms=11, mec="white")
        ax.plot(*X[y == 1].T, "s", color=C.orange, ms=11, mec="white")
        ax.set(
            title=f"{name}, J = {run.fun:.3f}",
            xticks=[0, 1],
            yticks=[0, 1],
            xlabel="$x_1$",
        )
        print(name, expit(ones(expit(ones(X) @ Theta1.T)) @ Theta2.T).ravel().round(3))
    fig.colorbar(mesh, ax=axes[2], label="output $h$", ticks=[0, 0.5, 1])
    fig.tight_layout()
    save(fig, __file__, "09_xor_starts.svg")


def digits():
    data = loadmat(ROOT / "src/exercise_3/data/data.mat")
    X, label = data["X"], data["y"].ravel().astype(int) % 10  # the file calls zero "10"
    Y = np.eye(10)[label]
    rng = np.random.default_rng(0)
    order = rng.permutation(5000)
    train, test = order[:4000], order[4000:]
    start = rng.uniform(-0.12, 0.12, 25 * 401 + 10 * 26)

    def accuracy(v, rows):
        Theta1, Theta2 = unpack(v, 25, 400)
        scores = ones(expit(ones(X[rows]) @ Theta1.T)) @ Theta2.T
        return np.mean(scores.argmax(1) == label[rows])

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for lam, color in [(0, C.red), (1, C.aqua)]:
        history = []

        def record(v, history=history):
            history.append(
                [cost_gradient(v, X[r], Y[r], 0, 25)[0] for r in (train, test)]
            )

        run = minimize(
            cost_gradient, start, args=(X[train], Y[train], lam, 25), jac=True,
            method="L-BFGS-B", callback=record, options={"maxiter": 200},
        )  # fmt: skip
        history = np.array(history)
        steps = np.arange(1, len(history) + 1)
        left.semilogy(
            steps, history[:, 1], color=color, label=rf"test, $\lambda={lam}$"
        )
        left.semilogy(
            steps,
            history[:, 0],
            color=color,
            ls="--",
            label=rf"training, $\lambda={lam}$",
        )
        print(
            lam,
            "train",
            accuracy(run.x, train),
            "test",
            accuracy(run.x, test),
            history[-1],
        )
    left.set(
        title="Training with L-BFGS",
        xlabel="iteration",
        ylabel="cost without the penalty",
    )
    left.set_ylim(1e-3, 10)
    left.legend(loc="lower left", fontsize=9)

    for v, color, name in [
        (start, C.aqua, "random"),
        (np.full(start.size, 0.1), C.red, "all equal"),
    ]:
        costs = []
        for _ in range(400):
            cost, gradient = cost_gradient(v, X[train], Y[train], 1, 25)
            costs.append(cost)
            v = v - gradient
        right.plot(costs, color=color, label=f"starting weights {name}")
        print(
            name,
            costs[-1],
            accuracy(v, test),
            "spread",
            np.ptp(unpack(v, 25, 400)[0], 0).max(),
        )
    right.set(
        title=r"Gradient descent, $\alpha=1$",
        xlabel="step",
        ylabel=r"cost $J(\Theta)$",
        ylim=(0, 8),
    )
    right.legend()
    fig.tight_layout()
    save(fig, __file__, "09_digits.svg")


if __name__ == "__main__":
    use_style()
    hand_network()
    gradient_check()
    xor_starts()
    digits()
