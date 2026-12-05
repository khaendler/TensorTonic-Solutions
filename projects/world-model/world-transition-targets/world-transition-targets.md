## Why predict the change

In most environments one step moves the state only a little. A network that predicts the next state directly must first learn to copy its input, which wastes capacity and makes small errors look large. Predicting the change and adding it back is the standard choice in model-based reinforcement learning, for example in PETS (Chua et al. 2018).

## Why padding exists

Episodes end at different times, but tensors must be rectangular, so shorter episodes are padded. A model trained on padding learns transitions that never happened, so the padded steps must be removed before training.