import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    indices = np.arange(N)

    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(indices)
        
    folds = np.array_split(indices, k)

    splits = [{"train_idx": np.concatenate([folds[j] for j in range(k) if j != i]), "val_idx": folds[i]} for i in range(k)]

    return splits
    