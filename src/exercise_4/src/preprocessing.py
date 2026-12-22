"""Reading the digits and the ready-made weights of exercise 4."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.io


def read_data(
    path: Path, input_label: str = "X", output_label: str = "y"
) -> tuple[np.ndarray, np.ndarray]:
    """Read a MATLAB file. Returns the m x 400 pixels and the m labels as a flat vector."""
    data = scipy.io.loadmat(path)
    return data[input_label], data[output_label].ravel().astype(int)


def include_intercept(x: np.ndarray) -> np.ndarray:
    """Put a column of ones in front of the features, the partner of theta_0."""
    if x.ndim == 1:
        x = x[:, np.newaxis]
    return np.column_stack([np.ones(len(x)), x])


def map_labels(y: np.ndarray) -> np.ndarray:
    """MATLAB counts from 1, so the file stores the digit 0 under the label 10. Undo that."""
    return np.where(y == 10, 0, y)


def roll_weights(weights: Sequence[np.ndarray]) -> np.ndarray:
    """Write all weight matrices, row after row, into one long vector for the optimizer."""
    return np.concatenate([weight.ravel() for weight in weights])


def read_weights(path: Path, column_names: Sequence[str]) -> tuple[np.ndarray, ...]:
    """Read the named weight matrices from a MATLAB file, in the given order.

    In the file, the ten output units stand for the digits 1, 2, ..., 9, 0. The
    rows of the output matrix ``Theta2`` are turned round by one, so that here
    output unit k stands for the digit k.
    """
    data = scipy.io.loadmat(path)
    missing = [name for name in column_names if name not in data]
    if missing:
        raise ValueError(f"{missing} not found in {path}")
    return tuple(
        np.roll(data[name], 1, axis=0) if name == "Theta2" else data[name]
        for name in column_names
    )
