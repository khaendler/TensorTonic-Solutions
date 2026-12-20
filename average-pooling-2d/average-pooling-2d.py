import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def average_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping average-pooled windows.
    """
    x = np.asarray(X, dtype=float)
    KH, KW = pool_size, pool_size
    H, W = x.shape

    # Remove incomplete windows at the edges
    x = x[:H // KH * KH, :W // KW * KW]

    # Split into pooling windows
    x = x.reshape(H // KH, KH, W // KW, KW)

    # Max over each pooling window
    return x.mean(axis=(1, 3))