"""Small helpers."""

import numpy as np


def select_n_random_rows(
    x: np.ndarray, n: int = 20, seed: int | None = None
) -> np.ndarray:
    """Return the indices of ``n`` different random rows of ``x``."""
    return np.random.default_rng(seed).choice(len(x), n, replace=False)
