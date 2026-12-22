"""Reading the data of exercise 5."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import scipy.io


def read_data(path: Path, column_names: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    """Read variables from a MATLAB file. Each is a single column and becomes a flat vector."""
    raw_data = scipy.io.loadmat(path)
    return tuple(raw_data[name].ravel() for name in column_names)


def include_intercept(x_datasets: Iterable[np.ndarray]) -> list[np.ndarray]:
    """Put a column of ones in front of every data set, the partner of theta_0."""
    return [np.column_stack([np.ones(len(x)), x]) for x in x_datasets]
