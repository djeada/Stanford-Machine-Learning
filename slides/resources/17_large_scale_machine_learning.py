"""Figures for note 17: batch, stochastic and online gradient descent, map-reduce.

The food trucks are real (exercise 1). The other data are simulated.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style


def trucks():
    x, y = np.loadtxt(ROOT / "src/exercise_1/data/data1.txt", delimiter=",").T
    return np.column_stack([np.ones(len(x)), (x - x.mean()) / x.std()]), y


def descend(X, y, size, alpha, passes, link=lambda z: z, seed=0, every=1):
    """Gradient descent on groups of ``size`` examples; returns theta along the way."""
    rng = np.random.default_rng(seed)
    theta = np.zeros(X.shape[1])
    path, seen = [theta], [0]
    step = 0
    for _ in range(passes):
        order = rng.permutation(len(y))
        for start in range(0, len(y), size):
            rows = order[start : start + size]
            rate = alpha(step) if callable(alpha) else alpha
            theta = theta - rate * X[rows].T @ (link(X[rows] @ theta) - y[rows]) / len(
                rows
            )
            step += 1
            if step % every == 0:
                path.append(theta)
                seen.append(seen[-1] + len(rows) * every)
    return np.array(path), np.array(seen)


def draw_paths():
    X, y = trucks()
    best = np.linalg.lstsq(X, y, rcond=None)[0]
    a, b = np.meshgrid(np.linspace(-0.6, 8.6, 120), np.linspace(-0.6, 7.6, 120))
    J = np.mean((a[..., None] + b[..., None] * X[:, 1] - y) ** 2, axis=2) / 2
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for ax, size, passes, title in (
        (axes[0], 97, 20, "All 97 examples per step"),
        (axes[1], 10, 2, "10 examples per step"),
        (axes[2], 1, 2, "1 example per step"),
    ):
        path, _ = descend(X, y, size, 0.1, passes)
        ax.contour(a, b, J, levels=J.min() + np.arange(0.4, 7, 0.8) ** 2, cmap=BLUES.reversed(), linewidths=0.8, alpha=0.6)  # fmt: skip
        ax.plot(*path.T, ".-", color=C.orange, lw=1.1, ms=4)
        ax.plot(*best, "X", color=C.ink, ms=10)
        ax.set(xlabel=r"$\theta_0$", xlim=(-0.6, 8.6), ylim=(-0.6, 7.6))
        ax.set_title(f"{title}\n{passes} passes, {len(path) - 1} steps")
    axes[0].set_ylabel(r"$\theta_1$")
    save(fig, __file__, "17_paths.svg")


def clicks(m=100_000, n=20):
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(m), rng.normal(size=(m, n))])
    theta = np.r_[-1, rng.normal(0, 0.4, n)]
    return X, (rng.random(m) < expit(X @ theta)).astype(float)


def log_loss(X, y, theta):
    z = X @ theta
    return np.mean(np.logaddexp(0, z) - y * z)


def newton(X, y):
    theta = np.zeros(X.shape[1])
    for _ in range(12):
        h = expit(X @ theta)
        H = (X * (h * (1 - h))[:, None]).T @ X
        theta = theta - np.linalg.solve(H, X.T @ (h - y))
    return theta


def draw_convergence():
    X, y = clicks()
    best = log_loss(X, y, newton(X, y))
    print("lowest cost", best, "at zero", log_loss(X, y, np.zeros(21)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for size, alpha, passes, every, color, label in (
        (len(y), 4.0, 50, 1, C.blue, "all examples"),
        (100, 0.3, 5, 10, C.aqua, "100 examples"),
        (1, 0.02, 2, 1000, C.orange, "1 example"),
    ):
        path, seen = descend(X, y, size, alpha, passes, expit, every=every)
        path, seen = path[1:], seen[1:] / len(y)
        keep = np.unique(np.geomspace(1, len(path), 90).astype(int)) - 1
        extra = [log_loss(X, y, t) - best for t in path[keep]]
        left.loglog(seen[keep], extra, "-", color=color, label=label)
        print(
            label,
            {p: extra[np.argmin(np.abs(seen[keep] - p))] for p in (0.1, 1, 2, 5, 50)},
        )
    left.set(
        title="Work needed to get close",
        xlabel="passes through the 100 000 examples",
        ylabel="cost above the lowest possible",
    )
    left.legend(title="per step", loc="lower left")
    left.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])

    for alpha, color, label in (
        (0.1, C.red, r"$\alpha=0.1$"),
        (0.003, C.violet, r"$\alpha=0.003$"),
        (lambda t: 200 / (t + 2000), C.aqua, r"$\alpha=200/(t+2000)$"),
    ):
        path, seen = descend(X, y, 1, alpha, 2, expit, every=1000)
        extra = [log_loss(X, y, t) - best for t in path[1:]]
        right.semilogy(seen[1:] / len(y), extra, color=color, label=label, lw=1.6)
        print(label, "late median", np.median(extra[-50:]))
    right.set(title="One example per step", xlabel="passes")
    right.legend()
    save(fig, __file__, "17_convergence.svg")


def drifting_clicks(m=60_000, seed=2):
    """Clicks on phones whose attraction changes: users turn from price to camera."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(m), rng.normal(size=(m, 2))])
    turn = np.clip((np.arange(m) - 20_000) / 20_000, 0, 1)
    truth = np.column_stack([np.full(m, -1.0), 1.5 * (1 - turn), 1.5 * turn])
    p = expit(np.sum(X * truth, axis=1))
    return X, (rng.random(m) < p).astype(float), p


def online(X, y, rate):
    """Predict first, then learn from the answer. Returns the predictions."""
    theta, h = np.zeros(X.shape[1]), np.empty(len(y))
    for t, (x, target) in enumerate(zip(X, y)):
        h[t] = expit(x @ theta)
        theta = theta - rate(t) * (h[t] - target) * x
    return h


def draw_online():
    X, y, p = drifting_clicks()
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
    window = 2000

    def smooth(h):
        loss = -np.log(np.where(y == 1, h, 1 - h))
        return loss.reshape(-1, window).mean(axis=1)

    middle = np.arange(window / 2, len(y), window) / 1000
    for h, color, label in (
        (online(X, y, lambda t: 0.02 if t < 10_000 else 0), C.red, "learning stopped after 10 000"),
        (online(X, y, lambda t: 5 / (t + 50)), C.violet, r"$\alpha=5/(t+50)$"),
        (online(X, y, lambda t: 0.02), C.aqua, r"$\alpha=0.02$ for ever"),
        (p, C.gray, "true probabilities"),
    ):  # fmt: skip
        ax.plot(middle, smooth(h), color=color, label=label, ls="--" if h is p else "-")
        print(label, smooth(h)[[7, -1]].round(3), smooth(h)[-10:].mean().round(3))
    ax.axvspan(20, 40, color=C.light, alpha=0.4, lw=0)
    ax.text(30, 0.47, "tastes change", ha="center", color=C.gray)
    ax.set(title="Learning from a stream of visitors", xlabel="visitors in thousands")
    ax.set(ylabel="log loss, last 2000 visitors", ylim=(0.45, None))
    ax.legend(loc="upper left")
    save(fig, __file__, "17_online.svg")


def draw_map_reduce():
    fig, ax = plt.subplots(figsize=(11.5, 3.9))
    ax.set_axis_off()
    x = np.linspace(-1, 1, 6)
    boxes = []
    for row, (rows, color) in enumerate([(slice(0, 2), C.blue), (slice(2, 6), C.aqua)]):
        error = -(1 + 2 * x[rows])
        total = np.array([error.sum(), error @ x[rows]]) + 0.0
        height = 2.2 - 1.6 * row
        values = ", ".join(f"{v:.1f}" for v in x[rows]).replace("-", "−")
        numbers = f"({total[0]:.2f}, {total[1]:.2f})".replace("-", "−")
        ax.text(0, height, f"{len(error)} examples\n$x$ = {values}", va="center", bbox={"boxstyle": "round,pad=0.6", "fc": "white", "ec": color, "lw": 2})  # fmt: skip
        ax.text(4.1, height, f"worker {row + 1} adds up\n{numbers}", va="center", ha="center", bbox={"boxstyle": "round,pad=0.6", "fc": "white", "ec": color, "lw": 2})  # fmt: skip
        ax.annotate("", (3.05, height), (1.45 + 0.85 * row, height), arrowprops={"arrowstyle": "->", "color": C.gray})  # fmt: skip
        ax.annotate("", (6.15, 1.4 + 0.25 * (1 - 2 * row)), (5.15, height), arrowprops={"arrowstyle": "->", "color": C.gray})  # fmt: skip
        boxes.append(total)
    g = sum(boxes) / 6
    text = f"master: sum, divided by 6\n({g[0]:.2f}, {g[1]:.2f})".replace("-", "−")
    ax.text(7.6, 1.4, text, va="center", ha="center", bbox={"boxstyle": "round,pad=0.6", "fc": "white", "ec": C.orange, "lw": 2})  # fmt: skip
    ax.annotate("", (5.6, -0.25), (7.6, 0.95), arrowprops={"arrowstyle": "->", "color": C.orange, "connectionstyle": "angle,angleA=90,angleB=0"})  # fmt: skip
    ax.text(
        5.5,
        -0.25,
        r"new $\theta$ to all workers",
        color=C.orange,
        va="center",
        ha="right",
    )
    ax.set(xlim=(-0.2, 9.1), ylim=(-0.5, 2.9))
    save(fig, __file__, "17_map_reduce.svg")


if __name__ == "__main__":
    use_style()
    draw_paths()
    draw_convergence()
    draw_online()
    draw_map_reduce()
