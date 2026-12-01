def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    n, d_in = len(X), len(X[0])
    _, d_out = len(W), len(W[0])

    out = [[sum(X[i][k] * W[k][j] for k in range(d_in)) + b[j] for j in range(d_out)] for i in range(n)]
    
    return out