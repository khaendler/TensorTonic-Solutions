import numpy as np

def chi2_independence(C: list) -> dict:
    """
    Returns a dictionary with chi2 and expected.
    """
    o = np.asarray(C, dtype=float)
    r = np.sum(o, axis=1)
    c = np.sum(o, axis=0)
    e = r[:, None] * c[None, :] / (np.sum(o))

    return {"chi2": np.sum((o - e) ** 2 / e), "expected": e}

    
    