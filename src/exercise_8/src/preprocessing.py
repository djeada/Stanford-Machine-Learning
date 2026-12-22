"""Reading the data of exercise 8."""

from pathlib import Path

import numpy as np
import scipy.io as sio


def read_data(
    path: Path, column_names: tuple[str, ...] = ("X",)
) -> tuple[np.ndarray, ...]:
    """Read variables from a MATLAB file. A single column becomes a flat vector."""
    data = sio.loadmat(path)
    columns = (data[name] for name in column_names)
    return tuple(c.ravel() if c.shape[1] == 1 else c for c in columns)


def read_ratings(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the ratings Y (movies x users) and the mask R that says where there is one.

    The file stores R as the numbers 0 and 1. As an index, NumPy takes these for the
    positions 0 and 1, so R has to become True and False.
    """
    y, r = read_data(path, ("Y", "R"))
    return y.astype(float), r.astype(bool)


def read_text_file(path: Path) -> list[str]:
    """Read the lines of a text file. The accents in the film titles are in Latin-1."""
    return Path(path).read_text(encoding="latin-1").splitlines()


def strip_ids(ids: list[str]) -> list[str]:
    """Turn "1 Toy Story (1995)" into "Toy Story (1995)"."""
    return [line.split(" ", 1)[1].strip() for line in ids]
