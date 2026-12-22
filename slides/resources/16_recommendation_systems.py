"""Figures for note 16: ratings, latent features and their errors (about 20 seconds).

The 100 000 movie ratings are those of programming exercise 8 (MovieLens).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mlviz import BLUES, C, save, use_style

no = np.nan
SMALL = np.array(
    [
        [5, 5, 0, 0, no],
        [5, no, no, 0, no],
        [no, 4, 0, no, no],
        [0, 0, 5, 4, no],
        [0, 0, 5, 0, no],
    ]
)


def load_ratings():
    data = loadmat(ROOT / "src/exercise_8/data/movies.mat")
    text = (ROOT / "src/exercise_8/data/movie_ids.txt").read_text(encoding="latin-1")
    names = [
        line.split(" ", 1)[1].strip() for line in text.splitlines() if line.strip()
    ]
    return data["Y"].astype(float), data["R"].astype(bool), names


def half_step(F, rated, E, lam):
    """Ridge regression for every row of E, with the rows of F as the examples."""
    I = lam * np.eye(F.shape[1])
    return np.array(
        [np.linalg.solve(F[r].T @ F[r] + I, F[r].T @ e[r]) for r, e in zip(rated, E)]
    )


def factorize(E, rated, k, lam, sweeps=20, seed=0):
    Theta = np.random.default_rng(seed).normal(0, 0.1, (E.shape[1], k))
    for _ in range(sweeps):
        X = half_step(Theta, rated, E, lam)
        Theta = half_step(X, rated.T, E.T, lam)
    return X, Theta


def damped_means(Y, rated, kappa=5):
    overall = Y[rated].mean()
    total = np.where(rated, Y, 0).sum(axis=1, keepdims=True)
    return (total + kappa * overall) / (rated.sum(axis=1, keepdims=True) + kappa)


def three_sets(rated, seed=0):
    """80 000 ratings for training, 10 000 for validation, 10 000 for the test."""
    order = np.random.default_rng(seed).permutation(np.flatnonzero(rated))
    masks = []
    for part in np.split(order, [80000, 90000]):
        mask = np.zeros(rated.shape, bool)
        mask.flat[part] = True
        masks.append(mask)
    return masks


def rmse(P, Y, mask):
    return np.sqrt(np.mean((P - Y)[mask] ** 2))


def draw_table():
    rated = ~np.isnan(SMALL)
    mu = np.nanmean(SMALL, axis=1, keepdims=True)
    X, Theta = factorize(np.where(rated, SMALL - mu, 0), rated, 2, 0.1, 500)
    movies = ["Love at last", "Romance forever", "Cute puppies of love"]
    movies += ["Nonstop car chases", "Swords vs. karate"]
    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, 3.9), sharey=True, layout="constrained"
    )
    for ax, table, title in (
        (axes[0], SMALL, "The ratings we have"),
        (axes[1], mu + X @ Theta.T, "The table filled in"),
    ):
        ax.imshow(table, cmap=BLUES, vmin=0, vmax=13, aspect="auto")
        for i in range(5):
            for j in range(5):
                known = rated[i, j]
                if ax is axes[0]:
                    text = f"{table[i, j]:.0f}" if known else "?"
                else:
                    text = f"{max(table[i, j], 0):.1f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=12, color=C.ink if known else C.red, fontweight="normal" if known else "bold")  # fmt: skip
        ax.set(title=title, yticks=range(5), yticklabels=movies)
        ax.set_xticks(range(5), ["Alice", "Bob", "Carol", "Dave", "Eve"])
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    save(fig, __file__, "16_table.svg")


def draw_errors(Y, rated):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    counts = rated.sum(axis=1)
    means = np.where(rated, Y, 0).sum(axis=1) / counts
    left.semilogx(counts, means, "o", ms=3.5, alpha=0.4, color=C.blue, mew=0)
    left.axhline(Y[rated].mean(), color=C.gray, lw=1.2, ls="--")
    left.text(330, 3.33, "all ratings", color=C.gray, fontsize=10)
    left.set(title="1682 movies", xlabel="number of ratings", ylabel="mean rating")

    train, val, test = three_sets(rated)
    base = damped_means(Y, train)
    overall = Y[train].mean()
    everywhere = np.broadcast_to(base, Y.shape)
    print(
        "overall mean",
        [round(rmse(np.full(Y.shape, overall), Y, m), 3) for m in (val, test)],
    )
    print("movie means", [round(rmse(everywhere, Y, m), 3) for m in (val, test)])
    lams = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]
    curves = []
    for lam in lams:
        X, Theta = factorize(Y - base, train, 10, lam)
        P = base + X @ Theta.T
        curves.append([rmse(P, Y, m) for m in (train, val, test)])
        print("lambda", lam, np.round(curves[-1], 3))
    curves = np.array(curves)
    right.semilogx(lams, curves[:, 0], "o-", ms=5, color=C.blue, label="training")
    right.semilogx(lams, curves[:, 1], "o-", ms=5, color=C.orange, label="validation")
    best = curves[:, 1].argmin()
    right.plot(lams[best], curves[best, 1], "o", ms=14, mfc="none", color=C.ink)
    right.axhline(rmse(everywhere, Y, val), color=C.gray, lw=1.2, ls="--")
    right.text(3.4, rmse(everywhere, Y, val) + 0.008, "always the movie mean", color=C.gray, fontsize=10)  # fmt: skip
    right.set(title="Ten learned features", xlabel=r"$\lambda$", ylabel="RMSE in stars")
    right.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    right.legend(loc="lower right")
    save(fig, __file__, "16_errors.svg")


def draw_map(Y, rated, names):
    base = damped_means(Y, rated)
    X, Theta = factorize(Y - base, rated, 2, 10, 60)
    # Turn the axes so that the first one accounts for most of the predictions.
    U, s, _ = np.linalg.svd(
        X @ np.linalg.cholesky(Theta.T @ Theta), full_matrices=False
    )
    Z = U * s / np.sqrt(len(Theta))
    Z *= np.sign(
        Z[[names.index("Raging Bull (1980)"), names.index("Volcano (1997)")], [0, 1]]
    )
    shown = {
        "Raging Bull (1980)": (6, 4), "Taxi Driver (1976)": (6, -12),
        "Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963)": (-84, -5),
        "Pulp Fiction (1994)": (6, -4), "Leaving Las Vegas (1995)": (7, -4),
        "Star Wars (1977)": (-49, -12), "Empire Strikes Back, The (1980)": (-30, 9),
        "Independence Day (ID4) (1996)": (-60, 8), "Volcano (1997)": (-58, 6),
        "Air Force One (1997)": (7, 0), "Dante's Peak (1997)": (-30, 9),
        "Clockwork Orange, A (1971)": (-108, -4), "G.I. Jane (1997)": (-52, -4),
        "English Patient, The (1996)": (-60, -13), "Top Gun (1986)": (-45, -5),
        "Toy Story (1995)": (6, 4), "Casablanca (1942)": (6, 4), "Fargo (1996)": (-12, -14),
        "Conspiracy Theory (1997)": (-104, 0), "2001: A Space Odyssey (1968)": (-60, 9),
    }  # fmt: skip
    popular = rated.sum(axis=1) >= 50
    fig, ax = plt.subplots(figsize=(10.5, 6))
    ax.scatter(*Z[popular].T, s=9, color=C.light)
    for name, shift in shown.items():
        z = Z[names.index(name)]
        short = name.split(" (")[0].split(" or:")[0]
        for article in (", The", ", A"):
            short = article[2:] + " " + short.removesuffix(article) if short.endswith(article) else short  # fmt: skip
        ax.plot(*z, "o", ms=6, color=C.orange)
        ax.annotate(short, z, shift, textcoords="offset points", fontsize=9.5)
    ax.set(xlabel="first learned feature", ylabel="second learned feature")
    ax.set_title("Movies with at least 50 ratings")
    save(fig, __file__, "16_map.svg")


if __name__ == "__main__":
    use_style()
    draw_table()
    ratings, mask, titles = load_ratings()
    draw_errors(ratings, mask)
    draw_map(ratings, mask, titles)
