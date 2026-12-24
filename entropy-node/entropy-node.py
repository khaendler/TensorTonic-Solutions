import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    y = np.array(y)
    N = y.size

    if N == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)

    entropy = np.log2(N) - np.dot(counts, np.log2(counts)) / N

    return float(entropy)

    
    