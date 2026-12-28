## Stored versus used

Mixtral 8x7B stores about 47 billion parameters but uses about 13 billion per token, because only the feed-forward layers are split into experts and each token uses 2 of 8. The attention layers are shared by every token, which is why the total is not 8 times 7 billion.

## Fine-grained and shared experts

DeepSeekMoE splits each expert into smaller ones and routes to more of them, so a token can combine many specialists for the same compute. A few shared experts catch common knowledge every token needs, so the routed experts do not all have to learn it.