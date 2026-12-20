import numpy as np 
from numpy.lib.stride_tricks import sliding_window_view


def conv2d(image: list, kernel: list, stride: int = 1, padding: int = 0) -> list:
    """
    Returns a two-dimensional list.
    """
    x = np.asarray(image, dtype=float)
    kernel = np.asarray(kernel, dtype=float)
    KH, KW = kernel.shape

    padded = np.pad(x, padding, mode='constant')
    windows = sliding_window_view(padded, (KH, KW))
    y = np.einsum('ijuv,uv->ij', windows[::stride, ::stride], kernel, optimize=True)
    
    return y