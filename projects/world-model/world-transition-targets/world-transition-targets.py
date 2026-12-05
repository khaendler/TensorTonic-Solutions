import torch


def make_targets(states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, lengths: torch.Tensor) -> dict:
    """
    Returns the model inputs (state and action) and targets (change in state and reward) for every real step.
    """
    inputs = torch.cat([states[:, :-1], actions], dim=-1)
    changes = states[:, 1:] - states[:, :-1]
    targets = torch.cat([changes, rewards[..., None]], dim=-1)
    steps = torch.arange(actions.shape[1])
    real = steps[None, :] < lengths[:, None]
    return {"inputs": inputs[real], "targets": targets[real]}
