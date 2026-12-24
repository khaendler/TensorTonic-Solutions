import numpy as np


def color_to_grayscale(image: list) -> list:
    """
    Returns the luminance value of every RGB pixel.
    """
    x = np.asarray(image, dtype=float)
    w = np.array([0.299, 0.587, 0.114])
    
    out = x @ w

    return out