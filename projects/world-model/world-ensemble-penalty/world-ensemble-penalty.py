import torch


def cautious_choice(weights: torch.Tensor, biases: torch.Tensor, state: torch.Tensor, candidates: torch.Tensor, caution: float) -> dict:
    """
    Returns every candidate's cautious score (mean minus caution times spread of the members' returns) and the best index.
    """
    members = weights.shape[0]
    n, horizon, _ = candidates.shape
    d = state.shape[0]
    returns = torch.zeros((members, n))
    for m in range(members):
        states = state.expand(n, d)
        m_returns = torch.zeros(n)
        for t in range(horizon):
            out = torch.cat([states, candidates[:, t]], dim=1) @ weights[m] + biases[m]
            states = states + out[:, :d]
            m_returns = m_returns + out[:, d]
            
        returns[m] = m_returns

    scores = returns.mean(dim=0) - caution * returns.std(dim=0, correction=0)
    return {"scores": scores, "best": int(torch.argmax(scores))}