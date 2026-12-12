def double_exponential_smoothing(series: list, alpha: float, beta: float) -> list:
    """
    Returns the smoothed level at every time step.
    """
    l = [series[0]]
    b = [series[1] - series[0]]
    for i in range(1, len(series)):
        l.append(alpha * series[i] + (1 - alpha) * (l[i-1] + b[i-1]))
        b.append(beta * (l[i] - l[i-1]) + (1 - beta) * b[i-1])

    return l