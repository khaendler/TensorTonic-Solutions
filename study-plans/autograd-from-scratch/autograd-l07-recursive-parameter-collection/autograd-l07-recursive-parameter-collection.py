import torch

def recursive_parameter_collection(weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns a list of scalar parameter views and its integer count.
    """
    res = []
    for w, b in zip(weights, biases):
        for neuron_idx in range(w.shape[0]):
            for input_idx in range(w.shape[1]):
                res.append(w[neuron_idx, input_idx])
            res.append(b[neuron_idx])
    return (res, len(res))
