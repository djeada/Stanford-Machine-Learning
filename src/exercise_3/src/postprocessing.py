"""Judging a fitted model."""

import numpy as np
from algorithms import ModelBase


def accuracy(x: np.ndarray, y: np.ndarray, model: ModelBase) -> float:
    """Fraction of the examples (rows of ``x``) that get the right label."""
    # ravel: comparing shapes (m,) and (m, 1) would silently build an m x m table.
    return float(np.mean(model.predict(x) == np.ravel(y)))


def confusion_matrix(x: np.ndarray, y: np.ndarray, model: ModelBase) -> np.ndarray:
    """Count the answers: row = the digit in the image, column = the answer of the model."""
    counts = np.zeros((10, 10), dtype=int)
    np.add.at(counts, (np.ravel(y), model.predict(x)), 1)
    return counts
