"""K-means clustering and principal component analysis for exercise 7."""

import numpy as np
from PIL import Image


class KMeans:
    """K-means with ``k`` clusters.

    ``centroids_history`` holds the centroids at the start and after every step,
    ``distortion_history`` the mean squared distance of the points to the nearest of them.
    """

    def __init__(self, k: int):
        self.k = k
        self.centroids_history = []
        self.distortion_history = []

    @property
    def centroids(self) -> np.ndarray:
        return self.centroids_history[-1]

    @property
    def distortion(self) -> float:
        return self.distortion_history[-1]

    def fit(
        self,
        x: np.ndarray,
        max_iterations: int = 100,
        initial_centroids: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Alternate between the two steps until nothing changes any more.

        Without ``initial_centroids`` the start is ``k`` different points of ``x``,
        drawn with ``rng``.
        """
        if initial_centroids is None:
            initial_centroids = self._initialize_centroids(
                x, rng or np.random.default_rng()
            )
        centroids = np.array(initial_centroids, dtype=float)
        nearest, distances2 = self._assign(x, centroids)
        self.centroids_history = [centroids]
        self.distortion_history = [distances2.mean()]
        for _ in range(max_iterations):
            centroids = self._compute_centroids(x, nearest, centroids)
            previous = nearest
            nearest, distances2 = self._assign(x, centroids)
            self.centroids_history.append(centroids)
            self.distortion_history.append(distances2.mean())
            if np.array_equal(nearest, previous):
                break

    def fit_best_of(
        self, x: np.ndarray, starts: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Fit from several random starts and keep the run with the smallest distortion.

        Returns the final distortions of all runs.
        """
        distortions, best = [], None
        for _ in range(starts):
            self.fit(x, rng=rng)
            distortions.append(self.distortion)
            if best is None or self.distortion < best[1][-1]:
                best = self.centroids_history, self.distortion_history
        self.centroids_history, self.distortion_history = best
        return np.array(distortions)

    def assign(self, x: np.ndarray) -> np.ndarray:
        """The index of the nearest centroid, counted from 0, for every row of ``x``."""
        return self._assign(np.atleast_2d(x), self.centroids)[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The nearest centroid itself for every row of ``x``."""
        return self.centroids[self.assign(x)]

    def _initialize_centroids(
        self, x: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        # The rows of an image repeat, and two equal centroids would leave one without points.
        chosen = []
        for i in rng.permutation(len(x)):
            if not any(np.array_equal(x[i], c) for c in chosen):
                chosen.append(x[i])
            if len(chosen) == self.k:
                return np.array(chosen)
        raise ValueError(f"x has fewer than {self.k} different rows")

    @staticmethod
    def _assign(x: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Index of the nearest centroid, and the squared distance to it."""
        distances2 = np.sum((x[:, np.newaxis] - centroids) ** 2, axis=2)
        nearest = distances2.argmin(axis=1)
        return nearest, distances2[np.arange(len(x)), nearest]

    @staticmethod
    def _compute_centroids(
        x: np.ndarray, nearest: np.ndarray, previous: np.ndarray
    ) -> np.ndarray:
        """Move every centroid to the mean of its points. Without points it stays put."""
        centroids = previous.copy()
        for j in np.unique(nearest):
            centroids[j] = x[nearest == j].mean(axis=0)
        return centroids


class Pca:
    """Principal component analysis that keeps ``k`` directions.

    ``u`` holds all directions as columns, the most important first, and
    ``variances`` the variance of the data along each of them.
    """

    def __init__(self, k: int):
        self.k = k
        self.mean = None
        self.u = None
        self.variances = None

    def fit(self, x: np.ndarray) -> None:
        self.mean = x.mean(axis=0)
        centered = x - self.mean
        sigma = centered.T @ centered / len(x)
        self.u, self.variances, _ = np.linalg.svd(sigma)

    def project(self, x: np.ndarray) -> np.ndarray:
        """The k coordinates z along the first k directions."""
        return (np.atleast_2d(x) - self.mean) @ self.u[:, : self.k]

    def recover(self, z: np.ndarray) -> np.ndarray:
        """The point in the original space that belongs to the coordinates z."""
        return z @ self.u[:, : self.k].T + self.mean

    def retained_variance(self) -> np.ndarray:
        """The share of the variance that the first 1, 2, 3, ... directions keep."""
        return np.cumsum(self.variances) / self.variances.sum()


def reconstruct_image(
    model: KMeans, x: np.ndarray, original_shape: tuple[int, ...]
) -> Image.Image:
    """Replace every pixel (rows of ``x``, values 0 to 1) by its centroid colour."""
    # Round to the nearest of the 256 levels. A plain conversion would cut off the decimals.
    levels = np.rint(model.predict(x) * 255).astype(np.uint8)
    return Image.fromarray(levels.reshape(original_shape))
