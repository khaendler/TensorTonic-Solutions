import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    
    w = np.zeros(X.shape[1])
    b = 0.0
    N, D = X.shape
    
    for _ in range(steps):
        z = X @ w + b
        pred = _sigmoid(z)

        grad_w = X.T @ (pred - y) / N
        grad_b = np.mean(pred - y)
        
        w -= lr * grad_w
        b -= lr * grad_b
        
    return w, b