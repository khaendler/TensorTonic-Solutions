def count_moe_parameters(d_model: int, d_hidden: int, num_experts: int, top_k: int,
                         num_shared: int, segments: int) -> dict:
    """
    Returns {"total": int, "active": int} for one mixture-of-experts layer.
    """
    h = d_hidden / segments

    exp_params = 2 * d_model * h + h + d_model
    router_params = d_model * num_experts * segments
    total_params = (num_experts * segments + num_shared) * exp_params + router_params

    active = (top_k * segments + num_shared) * exp_params + router_params
    
    return {"total": int(total_params), "active": int(active)}
