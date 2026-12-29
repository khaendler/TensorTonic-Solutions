import torch


def assign_with_capacity(indices: torch.Tensor, num_experts: int, capacity_factor: float) -> dict:
    """
    Returns {"keep": bool (T, k), "load": int64 (E,), "dropped": int}.
    """
    T, k = indices.shape
    C = capacity_factor * T * k // num_experts

    keep = torch.zeros_like(indices, dtype=torch.bool)
    load = torch.zeros((num_experts,), dtype=torch.int64)
    dropped = 0
    
    for slot in range(k):
        for token in range(T):
            e = indices[token, slot]
            if load[e] < C:
                load[e] += 1
                keep[token, slot] = True
            else:
                dropped += 1

    return {
        "keep": keep,
        "load": load,
        "dropped": dropped
    }
