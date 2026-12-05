import torch


def cem_update(weight: torch.Tensor, bias: torch.Tensor, state: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
               noise: torch.Tensor, num_elites: int, low: float, high: float) -> dict:
    """
    Returns the refitted mean and standard deviation and the indices of the elite candidates, best first.
    """
    candidates = (mean + std * noise).clamp(low, high)
    n, horizon, _ = candidates.shape
    d = state.shape[0]
    states = state.expand(n, d)
    returns = torch.zeros(n)
    for t in range(horizon):
        out = torch.cat([states, candidates[:, t]], dim=1) @ weight + bias
        states = states + out[:, :d]
        returns = returns + out[:, d]
        
    order = sorted(range(n), key=lambda i: (-float(returns[i]), i))
    elites = order[:num_elites]
    chosen = candidates[elites]
    return {"mean": chosen.mean(dim=0), "std": chosen.std(dim=0, correction=0), "elites": elites}
