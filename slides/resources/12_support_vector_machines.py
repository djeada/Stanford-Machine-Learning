"""Figures for note 12: hinge loss, margin, C and Gaussian kernels (data of exercise 6)."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style

DATA = ROOT / "src/exercise_6/data"


def scatter(ax, X, y, size=36):
    ax.scatter(*X[y == 0].T, s=size, color=C.blue, lw=0, zorder=3)
    ax.scatter(*X[y == 1].T, s=size * 1.3, color=C.orange, marker="X", lw=0, zorder=3)


def draw_loss():
    z = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(z, np.log1p(np.exp(-z)), color=C.blue, label=r"logistic, $\log(1+e^{-z})$")
    ax.plot(z, np.maximum(0, 1 - z), color=C.orange, label=r"hinge, $\max(0,1-z)$")
    ax.plot(
        z, (z < 0) * 1.0, color=C.gray, lw=1.2, ls="--", label="misclassified or not"
    )
    ax.set(xlabel=r"$z=\theta^Tx$ for an example with $y=1$", ylabel="cost")
    ax.set_title("The support vector machine stops caring at 1")
    ax.legend()
    save(fig, __file__, "12_loss.svg")


def draw_margin():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
    X, y = np.array([[1, 0], [0, 1], [2, 2]]), np.array([0, 0, 1])
    q = np.array([-1.0, 4.0])
    left, right = axes
    for shift, style in ((1.5, "-"), (1, "--"), (2, "--")):
        left.axvline(shift, color=C.ink if style == "-" else C.gray, ls=style, lw=1.5)
    left.axvspan(1, 2, color=C.light, alpha=0.4, lw=0)
    left.set_title(r"$\Vert\theta\Vert=2$: street of width 1")
    for total, style in ((2.5, "-"), (1, "--"), (4, "--")):
        right.plot(
            q, total - q, color=C.ink if style == "-" else C.gray, ls=style, lw=1.5
        )
    right.fill_between(q, 1 - q, 4 - q, color=C.light, alpha=0.4, lw=0)
    right.set_title(r"$\Vert\theta\Vert=0.943$: street of width 2.12")
    right.annotate(
        "",
        (2, 2),
        (0.5, 0.5),
        arrowprops={"arrowstyle": "<->", "color": C.violet, "lw": 2},
    )
    left.annotate(
        "",
        (2, 2.4),
        (1, 2.4),
        arrowprops={"arrowstyle": "<->", "color": C.violet, "lw": 2},
    )
    for ax in axes:
        scatter(ax, X, y, 90)
        ax.set(
            xlim=(-0.6, 3),
            ylim=(-0.6, 3),
            aspect="equal",
            xlabel="$x_1$",
            ylabel="$x_2$",
        )
    save(fig, __file__, "12_margin.svg")


def draw_C():
    mat = loadmat(DATA / "data1.mat")
    X, y = mat["X"], mat["y"][:, 0].astype(int)
    fig, axes = plt.subplots(
        1, 3, figsize=(12.5, 4.4), sharey=True, layout="constrained"
    )
    q = np.linspace(-0.2, 4.8, 2)
    for ax, penalty in zip(axes, (0.1, 1, 100)):
        model = SVC(kernel="linear", C=penalty, tol=1e-6).fit(X, y)
        (a, b), c = model.coef_[0], model.intercept_[0]
        for level, style in ((0, "-"), (-1, "--"), (1, "--")):
            ax.plot(
                q,
                (level - c - a * q) / b,
                color=C.ink if level == 0 else C.gray,
                ls=style,
                lw=1.5,
            )
        scatter(ax, X, y)
        ax.scatter(
            *model.support_vectors_.T,
            s=120,
            facecolors="none",
            edgecolors=C.ink,
            zorder=4,
        )
        ax.set(xlim=(-0.2, 4.8), ylim=(1.4, 5), xlabel="$x_1$")
        ax.set_title(f"$C={penalty:g}$, width {2 / np.hypot(a, b):.2f}")
    axes[0].set_ylabel("$x_2$")
    save(fig, __file__, "12_c.svg")


def draw_landmarks():
    marks = np.array([[1.0, 3.0], [4.0, 2.6], [2.5, 0.7]])
    theta = np.array([-0.5, 1.0, 1.0, 0.0])
    a, b = np.meshgrid(np.linspace(-1, 6, 300), np.linspace(-1, 5, 300))
    grid = np.stack([a, b], axis=-1)
    f = np.exp(-((grid[..., None, :] - marks) ** 2).sum(-1) / 2)
    score = theta[0] + f @ theta[1:]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    shown = axes[0].contourf(a, b, f[..., 0], levels=np.linspace(0, 1, 11), cmap=BLUES)
    fig.colorbar(shown, ax=axes[0], label="$f_1$", ticks=[0, 0.5, 1])
    axes[0].set_title("Similarity to the first landmark")
    axes[1].contourf(a, b, score, levels=[0, 2], colors=[C.orange], alpha=0.2)
    axes[1].contour(a, b, score, levels=[0], colors=[C.ink])
    axes[1].set_title(r"Predict 1 where $f_1+f_2\geq 0.5$")
    for ax in axes:
        for k, (u, v) in enumerate(marks, 1):
            ax.plot(u, v, "s", color=C.violet)
            ax.annotate(
                f"$l^{{({k})}}$",
                (u, v),
                (8, 6),
                textcoords="offset points",
                color="white" if ax is axes[0] and k == 1 else C.ink,
                fontsize=14,
            )
        ax.set(xlabel="$x_1$", aspect="equal")
        ax.grid(False)
    for point, name, shift in (
        ((1.4, 2.8), "A", (-4, -18)),
        ((2.5, 1.0), "B", (-16, 4)),
    ):
        axes[1].plot(*point, "o", color=C.red)
        axes[1].annotate(name, point, shift, textcoords="offset points", color=C.red)
    axes[0].set_ylabel("$x_2$")
    save(fig, __file__, "12_landmarks.svg")


def draw_sigma():
    mat = loadmat(DATA / "data3.mat")
    X, y = mat["X"], mat["y"][:, 0].astype(int)
    X_cv, y_cv = mat["Xval"], mat["yval"][:, 0].astype(int)
    a, b = np.meshgrid(np.linspace(-0.7, 0.62, 300), np.linspace(-0.78, 0.65, 300))
    fig, axes = plt.subplots(
        1, 3, figsize=(12.5, 4.6), sharey=True, layout="constrained"
    )
    for ax, sigma in zip(axes, (0.03, 0.1, 1)):
        model = SVC(C=1, gamma=1 / (2 * sigma**2)).fit(X, y)
        score = model.decision_function(np.c_[a.ravel(), b.ravel()]).reshape(a.shape)
        ax.contourf(a, b, score, levels=[0, 1e9], colors=[C.orange], alpha=0.2)
        ax.contour(a, b, score, levels=[0], colors=[C.ink], linewidths=1.5)
        scatter(ax, X, y, 14)
        wrong = (
            100 * np.mean(model.predict(X) != y),
            100 * np.mean(model.predict(X_cv) != y_cv),
        )
        ax.set_title(rf"$\sigma={sigma:g}$")
        ax.set_xlabel(
            f"$x_1$\nerror: training {wrong[0]:.1f}%, validation {wrong[1]:.1f}%"
        )
    axes[0].set_ylabel("$x_2$")
    save(fig, __file__, "12_sigma.svg")


if __name__ == "__main__":
    use_style()
    draw_loss()
    draw_margin()
    draw_C()
    draw_landmarks()
    draw_sigma()
