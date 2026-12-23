import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pe = np.zeros((seq_len, d_model), dtype=float)
    
    pos = np.arange(seq_len)
    denom = base ** (2 * np.arange(0, np.ceil(d_model / 2)) / d_model)
    angles = pos[:, None] / denom[None, :]

    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, :pe[:, 1::2].shape[1]])

    return pe
    