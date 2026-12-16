import numpy as np

def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """labels: (batch,) ints -> (batch, num_classes) one-hot matrix."""
    return np.eye(num_classes)[labels]
