import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    if not seqs:
        return np.zeros((0, 0), dtype=int)
        
    N = len(seqs)
    L = max_len if max_len else max([len(seq) for seq in seqs], default=0)

    result = np.full((N, L), fill_value=pad_value, dtype=int)

    for i, seq in enumerate(seqs):
        n = min(len(seq), L)
        result[i, :n] = seq[:n]

    return result
    