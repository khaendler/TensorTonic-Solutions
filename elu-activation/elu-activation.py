import math

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    return [xi if xi > 0 else alpha * (math.exp(xi) - 1) for xi in x]