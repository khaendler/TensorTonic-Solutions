import numpy as np


def image_histogram(image: list) -> list:
    """
    Returns a list of intensity and count pairs.
    """
    x = np.asarray(image)

    counts = np.bincount(x.ravel(), minlength=256)
    indices = np.flatnonzero(counts)
    
    return np.stack([indices, counts[indices]], axis=1)