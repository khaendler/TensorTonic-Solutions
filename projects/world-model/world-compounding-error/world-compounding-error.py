import torch


def rollout_errors(weight: torch.Tensor, bias: torch.Tensor, states: torch.Tensor, actions: torch.Tensor, horizon: int) -> torch.Tensor:
    """
    Returns the average distance between imagined and real states after 1, 2, ..., horizon imagined steps.
    """
    d = states.shape[1]
    steps = actions.shape[0]
    errors = torch.zeros((horizon,))
    for j in range(1, horizon + 1):
        imagined = states[: steps - j + 1]
        for i in range(j):
            out = torch.cat([imagined, actions[i: i + steps - j + 1]], dim=1) @ weight + bias
            imagined = imagined + out[:, :d]
            
        errors[j-1] = (imagined - states[j: steps + 1]).norm(dim=1).mean()
        
    return errors
        
