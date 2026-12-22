"""Judging a fitted model."""

import numpy as np
from algorithms import LogisticRegression


def accuracy(x: np.ndarray, y: np.ndarray, model: LogisticRegression) -> float:
    """Fraction of the examples that the model puts into the right class."""
    return float(np.mean(model.predict(x) == np.ravel(y)))
