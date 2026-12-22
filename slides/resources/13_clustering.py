"""Figures for note 13: k-means on the points and the bird photo of exercise 7."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.cluster import KMeans
from sklearn.datasets import make_moons

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style

DATA = ROOT / "src/exercise_7/data"
X = loadmat(DATA / "data2.mat")["X"]
BIRD = loadmat(DATA / "bird_small.mat")["A"]
COLORS = np.array([C.blue, C.orange, C.aqua])


def assign(X, mu):
    squares = ((X[:, None] - mu) ** 2).sum(axis=2)
    return squares.argmin(axis=1), squares.min(axis=1).mean()


def update(X, c, mu):
    return np.array(
        [X[c == k].mean(axis=0) if np.any(c == k) else mu[k] for k in range(len(mu))]
    )


def run(X, mu):
    while True:
        c, cost = assign(X, mu)
        new = update(X, c, mu)
        if np.allclose(new, mu, atol=1e-12):
            return c, mu, cost
        mu = new


def random_starts(K, count=200):
    rng = np.random.default_rng(0)
    return [run(X, X[rng.choice(len(X), K, replace=False)]) for _ in range(count)]


def groups(ax, points, c, mu, size=16):
    ax.scatter(*points.T, s=size, color=COLORS[c], alpha=0.55, lw=0)
    ax.scatter(*mu.T, s=190, marker="X", color=COLORS[: len(mu)], ec=C.ink, lw=1.3)


def draw_steps():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharey=True, layout="constrained")
    mu = np.array([[3.0, 3.0], [6.0, 2.0], [8.0, 5.0]])
    axes[0].scatter(*X.T, s=16, color=C.gray, alpha=0.55, lw=0)
    axes[0].scatter(*mu.T, s=190, marker="X", color=COLORS, ec=C.ink, lw=1.3)
    axes[0].set_title("Start")
    c, cost = assign(X, mu)
    groups(axes[1], X, c, mu)
    axes[1].set_title(f"Assign: J = {cost:.2f}")
    new = update(X, c, mu)
    groups(axes[2], X, c, new)
    for k in range(3):
        axes[2].annotate(
            "", new[k], mu[k], arrowprops={"arrowstyle": "-", "color": C.ink}
        )
    axes[2].set_title(f"Move: J = {((X - new[c]) ** 2).sum(axis=1).mean():.2f}")
    c, mu, cost = run(X, mu)
    groups(axes[3], X, c, mu)
    axes[3].set_title(f"At rest: J = {cost:.2f}")
    for ax in axes:
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    save(fig, __file__, "13_steps.svg")


def draw_choice():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    runs = random_starts(3)
    stuck = max(
        (r for r in runs if r[2] < 3), key=lambda r: r[2]
    )  # the common bad ending
    groups(axes[0], X, stuck[0], stuck[1])
    axes[0].set(title=f"Stuck: J = {stuck[2]:.2f}", xlabel="$x_1$", ylabel="$x_2$")
    Ks = np.arange(1, 9)
    best = [min(r[2] for r in random_starts(K)) for K in Ks]
    axes[1].plot(Ks, best, "o-", color=C.blue)
    axes[1].plot(3, best[2], "o", ms=16, mfc="none", color=C.ink)
    axes[1].annotate("elbow", (3.15, 1.1), (4.3, 2.6), color=C.gray, arrowprops={"arrowstyle": "->", "color": C.gray})  # fmt: skip
    axes[1].set(title="300 points: an elbow", xlabel="$K$", ylabel="lowest cost $J$")
    pixels = BIRD.reshape(-1, 3) / 255
    Ks = [1, 2, 3, 4, 6, 8, 12, 16, 24]
    J = [KMeans(K, n_init=3, random_state=0).fit(pixels).inertia_ for K in Ks]
    axes[2].plot(Ks, np.array(J) / len(pixels), "o-", color=C.orange)
    axes[2].set(title="Colors of a photo: no clear one", xlabel="$K$")
    for ax in axes[1:]:
        ax.set_ylim(0, None)
    save(fig, __file__, "13_choice.svg")


def draw_bird():
    pixels = BIRD.reshape(-1, 3) / 255
    fig, axes = plt.subplots(
        2, 4, figsize=(12, 3.9), height_ratios=[8, 1], layout="constrained"
    )
    axes[0, 0].imshow(BIRD, interpolation="nearest")
    axes[0, 0].set_title("13 930 colors")
    for column, K in enumerate((16, 4, 2), 1):
        model = KMeans(K, n_init=5, random_state=0).fit(pixels)
        palette = np.clip(model.cluster_centers_, 0, 1)
        axes[0, column].imshow(
            palette[model.labels_].reshape(BIRD.shape), interpolation="nearest"
        )
        axes[0, column].set_title(f"K = {K}")
        order = palette.sum(axis=1).argsort()
        axes[1, column].imshow(palette[order][None], aspect="auto")
    for ax in axes.flat:
        ax.set_axis_off()
    save(fig, __file__, "13_bird.svg")


def draw_limits():
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    noise = rng.uniform(size=(300, 2))
    moons = make_moons(300, noise=0.06, random_state=0)[0]
    # Two groups that differ in x1 by six standard deviations, x2 in small units.
    tall = np.column_stack(
        [np.r_[rng.normal(0, 1, 150), rng.normal(6, 1, 150)], rng.normal(50, 15, 300)]
    )
    for ax, points, K, title in (
        (axes[0], noise, 3, "No groups at all"),
        (axes[1], moons, 2, "Groups that are not round"),
        (axes[2], tall, 2, "One feature in small units"),
    ):
        model = KMeans(K, n_init=20, random_state=0).fit(points)
        groups(ax, points, model.labels_, model.cluster_centers_)
        ax.set(title=title, xlabel="$x_1$")
    axes[0].set_ylabel("$x_2$")
    save(fig, __file__, "13_limits.svg")


if __name__ == "__main__":
    use_style()
    draw_steps()
    draw_choice()
    draw_bird()
    draw_limits()
