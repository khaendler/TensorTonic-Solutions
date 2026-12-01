import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    x = np.array(x)
    n = len(x)
    mean = np.mean(x)
    var = np.sum((x - mean)**2) / (n - 1)
    std = np.sqrt(var) 

    return {"variance": var, "standard_deviation": std}