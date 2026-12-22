"""Figures for note 14: PCA by hand, on the faces of exercise 7 and on handwritten digits."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import C, save, use_style

HAND = np.array([[5.0, 5.0], [4.0, 6.0], [1.0, 3.0], [2.0, 2.0]])


def draw_hand():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    mu = HAND.mean(axis=0)
    t = np.array([-3.3, 3.3])
    left, middle, right = axes
    u = np.array([1, 1]) / np.sqrt(2)
    feet = mu + np.outer((HAND - mu) @ u, u)
    for ax in (left, right):
        ax.plot(mu[0] + t * u[0], mu[1] + t * u[1], color=C.orange, label="PCA")
        ax.set(xlabel="$x_1$", xlim=(0, 6.2), ylim=(1, 7.2), aspect="equal")
    for p, q in zip(HAND, feet):
        left.plot(*np.transpose([p, q]), color=C.red, lw=1.5)
    left.plot(*feet.T, "o", mfc="white", color=C.orange)
    left.plot(*HAND.T, "o", color=C.blue, ms=9)
    left.plot(*mu, "X", color=C.ink, ms=10)
    left.set(title="Shortest perpendicular errors", ylabel="$x_2$")

    angle = np.linspace(0, 180, 361)
    directions = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    kept = np.mean(((HAND - mu) @ directions) ** 2, axis=0)
    middle.plot(angle, kept, color=C.orange, label="variance kept")
    middle.plot(angle, 5 - kept, color=C.red, label="mean squared error")
    middle.axvline(45, color=C.gray, ls=":", lw=1.2)
    middle.set(
        title="Turning the line",
        xlabel="angle of the line in degrees",
        xticks=range(0, 181, 45),
        ylim=(0, 5.8),
    )
    middle.legend(loc="upper right", fontsize=10)

    slope = 0.8
    right.plot(
        mu[0] + t * 0.8, mu[1] + slope * t * 0.8, color=C.aqua, label="regression"
    )
    for p in HAND:
        height = mu[1] + slope * (p[0] - mu[0])
        right.plot([p[0]] * 2, [p[1], height], color=C.red, lw=1.5)
    right.plot(*HAND.T, "o", color=C.blue, ms=9)
    right.set_title("Regression measures vertically")
    right.legend(loc="upper left")
    save(fig, __file__, "14_hand.svg")


def principal(X):
    mu = X.mean(axis=0)
    S, U = np.linalg.eigh((X - mu).T @ (X - mu) / len(X))
    return mu, U[:, ::-1], S[::-1]


def draw_faces(X, mu, U):
    fig, axes = plt.subplots(4, 8, figsize=(10, 5.6), layout="constrained")
    chosen = [0, 9, 18, 27, 36, 45, 54, 63]

    def show(ax, vector, limit):
        ax.imshow(vector.reshape(32, 32).T, cmap="gray", vmin=-limit, vmax=limit)

    for column, i in enumerate(chosen):
        show(axes[0, column], X[i], 128)
        for row, k in ((1, 100), (2, 16)):
            z = (X[i] - mu) @ U[:, :k]
            show(axes[row, column], mu + U[:, :k] @ z, 128)
        show(axes[3, column], U[:, column], np.abs(U[:, column]).max())
    names = ("1024 pixels", "$k=100$", "$k=16$", "$u^{(1)}$ to $u^{(8)}$")
    for row, name in zip(axes, names):
        row[0].set_ylabel(name, color=C.ink)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
        ax.spines[:].set_visible(False)
    save(fig, __file__, "14_faces.svg")


def draw_choice(S):
    data = loadmat(ROOT / "src/exercise_3/data/data.mat")
    X, y = data["X"], data["y"].ravel() % 10
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1000, stratify=y, random_state=0
    )
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(13.5, 4.3), layout="constrained"
    )
    share = np.cumsum(S) / S.sum()
    left.plot(np.arange(1, 1025), 100 * share, color=C.blue)
    for goal in (0.9, 0.95, 0.99):
        k = int(np.searchsorted(share, goal)) + 1
        left.plot(k, 100 * goal, "o", color=C.orange)
        left.annotate(f"{goal:.0%}: $k={k}$", (k, 100 * goal), (12, -13), textcoords="offset points", color=C.gray)  # fmt: skip
    left.set(
        title="Faces: variance kept", xlabel="$k$", ylabel="percent", ylim=(28, 102)
    )

    ks = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 400]
    scores = []
    for k in ks:
        pca = PCA(k).fit(X_train)
        a, b = pca.transform(X_train), pca.transform(X_test)
        models = LogisticRegression(max_iter=3000), KNeighborsClassifier(3)
        scores.append([m.fit(a, y_train).score(b, y_test) for m in models])
        print(k, f"kept {pca.explained_variance_ratio_.sum():.3f}", scores[-1])
    for curve, name, color in zip(
        np.transpose(scores),
        ("logistic regression", "3 nearest neighbors"),
        (C.aqua, C.violet),
    ):
        middle.semilogx(ks, 100 * curve, "o-", ms=5, color=color, label=name)
    middle.set(title="Digits: right on test images", xlabel="$k$ (log scale)")
    middle.set_xticks([1, 10, 100, 400], ["1", "10", "100", "400"])
    middle.legend(loc="lower right")

    z = PCA(2).fit_transform(X_train)
    if z[y_train == 0, 0].mean() < 0:
        z[:, 0] *= -1
    if z[y_train == 1, 1].mean() < 0:
        z[:, 1] *= -1
    right.scatter(*z.T, s=4, color=C.light, rasterized=True)
    for digit, color in ((0, C.blue), (1, C.orange), (7, C.aqua)):
        right.scatter(
            *z[y_train == digit].T,
            s=7,
            color=color,
            alpha=0.7,
            label=digit,
            rasterized=True,
        )
    right.set(title="Digits with $k=2$", xlabel="$z_1$", ylabel="$z_2$")
    right.legend(markerscale=3, loc="upper right", handletextpad=0.1)
    save(fig, __file__, "14_choice.svg")


if __name__ == "__main__":
    use_style()
    draw_hand()
    faces = loadmat(ROOT / "src/exercise_7/data/faces.mat")["X"]
    mean, U, S = principal(faces)
    draw_faces(faces, mean, U)
    draw_choice(S)
