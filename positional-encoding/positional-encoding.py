import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pos = np.arange(seq_len)[:, None]
    i = np.arange(np.ceil(d_model / 2))
    div = np.power(base, (2 * i) / d_model)
    angles = pos / div
    
    res = np.zeros((seq_len, d_model))
    res[:, 0::2] = np.sin(angles)
    res[:, 1::2] = np.cos(angles)[:, :d_model // 2]

    return res