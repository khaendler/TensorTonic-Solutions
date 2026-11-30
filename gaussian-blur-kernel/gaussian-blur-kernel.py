import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    center = size // 2
    weights = [[0] * size for _ in range(size)]
    total_sum = 0
    for i in range(size):
        for j in range(size):
            x = i - center
            y = j - center
            weight = math.exp(-(x**2 + y**2) / (2 * (sigma**2)))
            weights[i][j] = weight
            total_sum += weight

    for i in range(size):
        for j in range(size):
            weights[i][j] /= total_sum

    return weights