def robust_scaling(values: list) -> list:
    """
    Returns values centered by the median and scaled by the interquartile range.
    """
    def median(sorted_list):
        n = len(sorted_list)
        if not n:
            return 0
        if (n % 2 == 1):
            return sorted_list[n // 2]
        return (sorted_list[n // 2 - 1] + sorted_list[n // 2]) / 2

    s = sorted(values)
    q2 = median(s)
    q1 = median(s[:len(s) // 2])
    q3 = median(s[(len(s) + 1) // 2:])
    
    iqr = q3 - q1
    if iqr == 0:
        return [(v - q2) for v in values]
    return [(v - q2) / iqr for v in values]