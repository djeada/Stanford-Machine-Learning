"""Reading the digits and the ready-made weights of exercise 3."""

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


def read_weights(path: Path, column_names: Sequence[str]) -> tuple[np.ndarray, ...]:
    """Read the named weight matrices from a MATLAB file, in the given order."""
    data = scipy.io.loadmat(path)
    missing = [name for name in column_names if name not in data]
    if missing:
        raise ValueError(f"{missing} not found in {path}")
    return tuple(data[name] for name in column_names)
