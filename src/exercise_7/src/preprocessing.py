"""Reading and scaling the data of exercise 7."""

from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image


def read_data(
    path: Path, column_names: tuple[str, ...] = ("X",)
) -> tuple[np.ndarray, ...]:
    """Read variables from a MATLAB file."""
    data = sio.loadmat(path)
    return tuple(data[name] for name in column_names)


def pixels_to_points(pixels: np.ndarray) -> np.ndarray:
    """Turn a height x width x 3 image with levels 0 to 255 into rows (red, green, blue) in [0, 1]."""
    return pixels.reshape(-1, 3) / 255


def read_image(path: Path) -> tuple[np.ndarray, tuple[int, ...]]:
    """Read an image file of your own; return its pixels as points, and its shape."""
    pixels = np.asarray(Image.open(path).convert("RGB"))
    return pixels_to_points(pixels), pixels.shape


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

        # A constant column has no spread to divide by.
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
