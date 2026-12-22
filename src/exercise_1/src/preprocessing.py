"""Reading and scaling the data of exercise 1."""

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


class FeatureNormalizer:
    """Subtract the mean and divide by the standard deviation, column by column.

    Mean and deviation come from the data given to the constructor. New examples
    must be scaled with these same numbers.
    """

    def __init__(self, x: np.ndarray, excluded_columns: tuple[int, ...] = ()):
        """``excluded_columns`` stay as they are, e.g. ``(0,)`` for the column of ones."""
        x = np.asarray(x, dtype=float)
        self.means = x.mean(axis=0)
        self.stds = x.std(axis=0)

        # A constant column has no spread to divide by. Test the values themselves:
        # rounding in the mean can leave a tiny deviation that is not quite zero.
        constant = np.ptp(x, axis=0) == 0
        self.means[constant] = x[0, constant]
        self.stds[constant] = 1

        for i in excluded_columns:
            self.means[i] = 0
            self.stds[i] = 1

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x) - self.means) / self.stds

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x) * self.stds + self.means
