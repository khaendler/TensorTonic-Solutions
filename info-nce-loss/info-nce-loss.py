import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    Z1 = np.asarray(Z1)
    Z2 = np.asarray(Z2)

    S = (Z1 @ Z2.T) / temperature
    S = S - np.max(S, axis=1, keepdims=True)

    denominator = np.log(np.sum(np.exp(S), axis=1))
    losses = -np.log(np.exp(np.diag(S))) + denominator

    return np.mean(losses)