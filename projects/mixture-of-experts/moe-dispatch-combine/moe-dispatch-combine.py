import torch


def moe_combine(x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
                gates: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Returns a (T, d) tensor: for each token, the gate-weighted sum of its experts' outputs.
    """
    res = torch.zeros(x.shape, dtype=torch.float32)

    for e in range(w1.shape[0]):
        token, slot = torch.nonzero(indices == e, as_tuple=True)
        if len(token) == 0:
            continue

        hidden = torch.relu(x[token] @ w1[e] + b1[e])
        out = hidden @ w2[e] + b2[e]
        
        res.index_add_(0, token, gates[token, slot].unsqueeze(1) * out)
        
    return res
