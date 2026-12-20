import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    x = np.asarray(X, dtype=float)
    H, W = x.shape
    
    windows = sliding_window_view(x, (pool_size, pool_size))
    out = windows[::pool_size, ::pool_size].mean(axis=(-2, -1))
    return out