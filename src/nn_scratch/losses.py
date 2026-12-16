import numpy as np

EPS = 1e-12


def categorical_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    y_true: one-hot labels, shape (batch, classes)
    y_pred: softmax probabilities, shape (batch, classes)
    Returns the mean negative log-likelihood over the batch.
    """
    confidences = np.sum(y_pred * y_true, axis=1)
    return float(-np.mean(np.log(np.clip(confidences, EPS, 1.0))))


def categorical_cross_entropy_derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Gradient w.r.t. the logits (softmax + cross-entropy combined): (p - y) / batch."""
    return (y_pred - y_true) / y_true.shape[0]
