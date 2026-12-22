"""Anomaly detection with Gaussians, and collaborative filtering, for exercise 8."""

import numpy as np
from scipy import stats
from scipy.optimize import minimize


def compute_f1(predictions: np.ndarray, real_values: np.ndarray) -> float:
    """F1 = 2 tp / (2 tp + fp + fn), the harmonic mean of precision and recall."""
    predictions, real_values = (
        np.asarray(predictions) == 1,
        np.asarray(real_values) == 1,
    )
    tp = np.sum(predictions & real_values)
    mistakes = np.sum(predictions != real_values)
    return float(2 * tp / (2 * tp + mistakes)) if tp else 0.0


class GaussianDetector:
    """One Gaussian per feature. An example with a density below ``epsilon`` is an anomaly."""

    def __init__(self, mu: np.ndarray, sigma_2: np.ndarray):
        self.mu = mu
        self.sigma_2 = sigma_2
        self.epsilon = None

    @classmethod
    def from_array(cls, x: np.ndarray) -> "GaussianDetector":
        """Estimate the mean and the variance of every feature."""
        return cls(x.mean(axis=0), x.var(axis=0))

    def density(self, x: np.ndarray) -> np.ndarray:
        """p(x), the product of the densities of the features, for every row of ``x``."""
        return stats.norm.pdf(np.atleast_2d(x), self.mu, np.sqrt(self.sigma_2)).prod(
            axis=1
        )

    def select_threshold(
        self, x: np.ndarray, y: np.ndarray, candidates: np.ndarray | None = None
    ) -> tuple[float, float]:
        """Choose the epsilon with the best F1 on labelled examples (y = 1: anomaly).

        The flagged set changes only when epsilon passes the density of an example,
        so it is enough to try these densities, whatever their scale. Of several equally
        good values the smallest is taken. Pass ``candidates`` to search a grid instead.
        """
        density, y = self.density(x), np.ravel(y)
        if candidates is None:
            candidates = np.append(np.unique(density), np.inf)
        scores = [compute_f1(density < epsilon, y) for epsilon in candidates]
        best = int(np.argmax(scores))
        self.epsilon = float(candidates[best])
        return self.epsilon, scores[best]

    def is_anomaly(self, x: np.ndarray) -> np.ndarray:
        if self.epsilon is None:
            raise ValueError("Please select a threshold first.")
        return self.density(x) < self.epsilon


def collaborative_cost(
    x: np.ndarray, theta: np.ndarray, y: np.ndarray, r: np.ndarray, _lambda: float = 0.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """The cost J of collaborative filtering and its derivatives with respect to x and theta.

    ``x`` has a row of features for every movie and ``theta`` a row of tastes for every
    user. ``y`` holds the ratings (movies x users) and ``r`` is 1 where there is one.
    """
    errors = (x @ theta.T - y) * r
    cost = (np.sum(errors**2) + _lambda * (np.sum(theta**2) + np.sum(x**2))) / 2
    return cost, errors @ theta + _lambda * x, errors.T @ x + _lambda * theta


class CollaborativeFiltering:
    """Learn features of movies and tastes of users together, from the ratings alone."""

    def __init__(self, num_features: int = 10, _lambda: float = 10.0):
        self.num_features = num_features
        self._lambda = _lambda
        self.x = None
        self.theta = None
        self.mean = None

    def fit(
        self,
        y: np.ndarray,
        r: np.ndarray,
        rng: np.random.Generator | None = None,
        max_iterations: int = 300,
    ) -> None:
        """Minimize the cost from a small random start.

        The mean rating of every movie is subtracted first and added again in ``predict``.
        A user without ratings then gets the means, not zeros.
        """
        r = np.asarray(r, dtype=bool)
        y = np.where(r, y, 0).astype(float)
        counts = r.sum(axis=1)
        # A movie that nobody has rated gets the mean of all ratings.
        self.mean = np.where(
            counts > 0, y.sum(axis=1) / np.maximum(counts, 1), y.sum() / r.sum()
        )
        centered = y - self.mean[:, np.newaxis]

        num_movies, num_users = y.shape
        shape = (num_movies + num_users, self.num_features)

        def cost_and_gradient(parameters):
            x, theta = np.split(parameters.reshape(shape), [num_movies])
            cost, x_grad, theta_grad = collaborative_cost(
                x, theta, centered, r, self._lambda
            )
            return cost, np.vstack([x_grad, theta_grad]).ravel()

        # Equal starting values would stay equal, and all features would be the same one.
        start = 0.1 * (rng or np.random.default_rng()).normal(size=shape)
        result = minimize(
            cost_and_gradient,
            start.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_iterations},
        )
        self.x, self.theta = np.split(result.x.reshape(shape), [num_movies])

    def predict(self) -> np.ndarray:
        """The predicted rating of every movie (rows) by every user (columns)."""
        return self.x @ self.theta.T + self.mean[:, np.newaxis]

    def top_predictions(
        self, user: int, n: int = 10, allowed: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The n movies with the highest predictions for ``user``, the best first.

        ``allowed`` is True for the movies that may be recommended. Returns the
        predicted ratings and the indices of the movies.
        """
        ratings = self.x @ self.theta[user] + self.mean
        movies = np.arange(len(ratings)) if allowed is None else np.flatnonzero(allowed)
        best = movies[np.argsort(-ratings[movies], kind="stable")[:n]]
        return ratings[best], best
