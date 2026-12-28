## Why only k experts

Every expert has its own weights, so an MoE stores many more parameters than a dense layer. Running a token through only k of them keeps the compute per token close to that of one expert, so the model stores more knowledge for about the same cost.

## Renormalize or not

Mixtral renormalizes the top-k gates so they sum to 1. Switch Transformer (k = 1) and DeepSeekMoE keep the plain softmax probabilities instead. With k = 1 renormalizing would make every gate 1, so the router would get no learning signal through the gate; that is why Switch keeps the probability.