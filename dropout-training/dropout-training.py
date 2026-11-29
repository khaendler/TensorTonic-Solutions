import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x = np.asarray(x, float)
    
    probs = rng.random(x.shape) if rng else np.random.random(x.shape)
    dropout_pattern = np.where(probs < (1 - p), 1 / (1-p), 0)

    return x * dropout_pattern, dropout_pattern
    