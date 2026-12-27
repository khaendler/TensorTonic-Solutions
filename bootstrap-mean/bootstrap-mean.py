import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    x = np.asarray(x)
    n = x.size
    rng = np.random.default_rng(seed)

    indices = rng.integers(0, n, size=(n_bootstrap, n))
    means = x[indices].mean(axis=1)
    bootstrap_mean = means.mean()
    
    alpha = (1 - ci) / 2
    lower = np.quantile(means, alpha)
    upper = np.quantile(means, 1 - alpha)

    return {"bootstrap_mean": bootstrap_mean, "lower": lower, "upper": upper}

    
    
    