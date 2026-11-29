def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    n_relevant = len(relevant)
    relevant = set(relevant)

    numerator = 0
    for i in recommended[:k]:
        if i in relevant:
            numerator += 1

    return numerator / k, numerator / n_relevant