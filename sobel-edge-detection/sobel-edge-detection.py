import math
import numpy as np 
from numpy.lib.stride_tricks import sliding_window_view


def sobel_edges(image: list) -> list:
    """
    Returns the zero-padded Sobel gradient magnitude at every pixel.
    """
    x = np.asarray(image, dtype=float)
    kx = np.array([
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0]
    ], dtype=float)
    ky = np.array([
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0]
    ], dtype=float)
    
    padded = np.pad(x, 1, mode='constant')
    windows = sliding_window_view(padded, (3, 3))
    
    gx = np.einsum('ijuv,uv->ij', windows, kx)
    gy = np.einsum('ijuv,uv->ij', windows, ky)
    
    return np.sqrt(gx**2 + gy**2)