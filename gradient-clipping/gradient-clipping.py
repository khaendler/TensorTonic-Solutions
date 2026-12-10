import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    g = np.array(g)
    l2 = np.sqrt(np.sum(g * g))

    return g if l2 <= max_norm else g * max_norm / l2