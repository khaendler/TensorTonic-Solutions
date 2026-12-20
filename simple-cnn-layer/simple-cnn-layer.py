import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    x = np.asarray(x, dtype=float)
    kernel = np.asarray(W, dtype=float)
    bias = np.asarray(b, dtype=float)

    N, Cin, H, W = x.shape
    Cout, _, KH, KW = kernel.shape

    H_out = H - KH + 1
    W_out = W - KW + 1

    y = np.zeros((N, Cout, H_out, W_out), dtype=float)

    for u in range(KH):
        for v in range(KW):
            slice = x[:, :, u:u + H_out, v:v + W_out]
            y += np.einsum('ndij,cd->ncij', slice, kernel[:, :, u, v])

    y += bias[None, :, None, None]
    
    return y