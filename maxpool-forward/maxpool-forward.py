import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    x = np.asarray(X, dtype=float)
    H, W = x.shape
    
    windows = sliding_window_view(x, (pool_size, pool_size))
    out = windows[::stride, ::stride].max(axis=(-2, -1))
    return out