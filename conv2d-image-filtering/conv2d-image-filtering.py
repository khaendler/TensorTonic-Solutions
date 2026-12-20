import numpy as np 
from numpy.lib.stride_tricks import sliding_window_view


def conv2d(image: list, kernel: list, stride: int = 1, padding: int = 0) -> list:
    """
    Returns a two-dimensional list.
    """
    h = len(image)
    w = len(image[0])
    
    if padding == 0:
        padded = image
    else:
        pad_col = [0] * padding
        pad_row = [[0] * (len(image[0]) + 2 * padding)]
        padded = [
            pad_col + i_x + pad_col
            for i_x in image
        ]
        padded = pad_row + padded + pad_row

    k_h = len(kernel)
    k_w = len(kernel[0])
    h_out = int(((h + 2*padding - k_h) / stride) + 1)
    w_out = int(((w + 2*padding - k_w) / stride) + 1)

    output = [
        [0] * w_out
        for _ in range(h_out)
    ]
    for i in range(h_out):
        for j in range(w_out):
            for a in range(k_h):
                for b in range(k_w):
                    this_section = padded[i * stride + a][j * stride + b]
                    this_kernel = kernel[a][b]
                    output[i][j] += this_section * this_kernel

    return output