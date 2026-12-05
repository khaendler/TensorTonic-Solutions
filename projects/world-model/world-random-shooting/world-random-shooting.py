import torch


def random_shooting(weight: torch.Tensor, bias: torch.Tensor, state: torch.Tensor, candidates: torch.Tensor) -> dict:
    """
    Returns the index of the candidate with the highest predicted return, its first action, and that return.
    """
    n, horizon, _ = candidates.shape
    d = state.shape[0]
    states = state.expand(n, d)
    returns = torch.zeros(n)
    for t in range(horizon):
        out = torch.cat([states, candidates[:, t]], dim=1) @ weight + bias
        states = states + out[:, :d]
        returns = returns + out[:, d]
    best = torch.argmax(returns)
    return {"index": int(best), "action": candidates[best, 0].clone(), "return": float(returns[best])} 
