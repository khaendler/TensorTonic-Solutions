import torch


def top_k_gating(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (gates, indices), both of shape (T, k).
    """
    k_log, indices = torch.topk(logits, k)
    g = torch.softmax(k_log, dim=1)

    return (g, indices)
