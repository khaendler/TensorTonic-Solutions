import numpy as np


def image_histogram(image: list) -> list:
    """
    Returns a list of intensity and count pairs.
    """
    x = np.asarray(image)

    values, counts = np.unique(x, return_counts=True)

    return np.stack([values, counts], axis=1)