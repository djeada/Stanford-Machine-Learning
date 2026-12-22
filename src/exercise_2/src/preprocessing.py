"""Reading the data of exercise 2 and building polynomial features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_data(path: Path) -> np.ndarray:
    """Read a comma-separated file into a matrix with one example per row."""
    return np.loadtxt(path, delimiter=",", ndmin=2)


def split_input_output(
    data: np.ndarray, input_columns: tuple[int, ...], output_columns: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Split the columns into inputs and outputs; a single column becomes a flat vector."""
    x = data[:, input_columns]
    y = data[:, output_columns]
    if len(input_columns) == 1:
        x = x.ravel()
    if len(output_columns) == 1:
        y = y.ravel()
    return x, y


def include_intercept(x: np.ndarray) -> np.ndarray:
    """Put a column of ones in front of the features, the partner of theta_0."""
    if x.ndim == 1:
        x = x[:, np.newaxis]
    return np.column_stack([np.ones(len(x)), x])


@dataclass
class Data:
    """The examples of the two classes, kept apart for plotting."""

    positive: np.ndarray
    negative: np.ndarray

    @classmethod
    def from_data(cls, x: np.ndarray, y: np.ndarray) -> "Data":
        return cls(positive=x[y == 1], negative=x[y == 0])


class FeatureMapper:
    """All products x1^a * x2^b with a + b <= ``n_degrees``, including the constant 1.

    For degree 6 these are 28 columns, in the order 1, x1, x2, x1^2, x1 x2, x2^2, ...
    """

    def __init__(self, n_degrees: int = 6):
        self.n_degrees = n_degrees

    def map(self, x1_col: np.ndarray, x2_col: np.ndarray) -> np.ndarray:
        columns = [
            x1_col ** (degree - b) * x2_col**b
            for degree in range(self.n_degrees + 1)
            for b in range(degree + 1)
        ]
        return np.column_stack(columns)
