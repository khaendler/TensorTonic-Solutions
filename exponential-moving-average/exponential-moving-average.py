import numpy as np

def exponential_moving_average(values: list, alpha: float) -> list:
    """
    Returns the exponential moving average at every position.
    """
    x = np.asarray(values)

    if alpha == 1:
        return x.copy()
        
    beta = 1 - alpha
    powers = beta ** np.arange(len(x))

    return powers * (
        x[0] + alpha * np.cumsum(
            np.concatenate(([0.0], x[1:] / powers[1:]))
        )
    )