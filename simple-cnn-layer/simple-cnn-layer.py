import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    x = np.asarray(x, dtype=float)
    kernel = np.asarray(W, dtype=float)
    bias = np.asarray(b, dtype=float)

    N, Cin, H, W = x.shape
    Cout, _, KH, KW = kernel.shape

    window = sliding_window_view(x, (KH, KW), axis=(2, 3))
    y = np.einsum('ndijuv,cduv->ncij', window, kernel, optimize=True)

    y += bias[None, :, None, None]
    
    return y