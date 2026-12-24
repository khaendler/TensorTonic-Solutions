import numpy as np


def image_histogram(image: list) -> list:
    """
    Returns a list of intensity and count pairs.
    """
    x = np.asarray(image)

    bin = np.bincount(x.flatten(), minlength=256)
    indices = np.nonzero(bin)[0]
    
    return np.stack([indices, bin[indices]], axis=1)