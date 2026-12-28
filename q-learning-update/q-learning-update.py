import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    Q = np.array(Q, dtype=float)

    y = r + gamma * Q[s_next].max()
    Q[s, a] = Q[s, a] + alpha * (y - Q[s, a])
    
    return Q