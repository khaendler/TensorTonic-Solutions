import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """
    x = np.array(image, dtype=np.float32)
    kernel = np.array(kernel, dtype=np.float32)

    H, W = x.shape
    KH, KW = kernel.shape
    
    padded = np.pad(x, KH // 2)
    windows = sliding_window_view(padded, (KH, KW))

    active = windows[..., kernel == 1]

    if operation == "erode":
        return np.all(active == 1, axis=-1).astype(int)

    elif operation == "dilate":
        return np.any(active == 1, axis=-1).astype(int)

    raise ValueError("Invalid operation")