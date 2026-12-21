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

    count = np.einsum("ijkl,kl->ij", windows, kernel)

    if operation == "erode":
        return (count == kernel.sum()).astype(int)

    elif operation == "dilate":
        return (count > 0).astype(int)

    raise ValueError("Invalid operation")