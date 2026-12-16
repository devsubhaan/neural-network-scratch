import numpy as np
from abc import ABC, abstractmethod


class Optimizer(ABC):
    @abstractmethod
    def step(self, layers: list) -> None:
        """Update every parameter in place using its stored gradient."""
        pass


class SGD(Optimizer):
    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def step(self, layers: list) -> None:
        for layer in layers:
            for parameter, gradient in layer.params():
                parameter -= self.learning_rate * gradient


class Adam(Optimizer):
    """
    Adam (Kingma & Ba, 2015).
        m = beta1 * m + (1 - beta1) * g          # running mean of gradients
        v = beta2 * v + (1 - beta2) * g^2        # running mean of squared gradients
        m_hat = m / (1 - beta1^t)                # bias correction (m, v start at 0)
        v_hat = v / (1 - beta2^t)
        param -= lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        # moment estimates per parameter, keyed by id() of the parameter array
        # (parameters are updated in place, so the same array persists across steps)
        self.m = {}
        self.v = {}

    def step(self, layers: list) -> None:
        self.t += 1
        bias1 = 1 - self.beta1 ** self.t
        bias2 = 1 - self.beta2 ** self.t

        for layer in layers:
            for parameter, gradient in layer.params():
                key = id(parameter)
                if key not in self.m:
                    self.m[key] = np.zeros_like(parameter)
                    self.v[key] = np.zeros_like(parameter)

                m = self.m[key]
                v = self.v[key]
                m *= self.beta1
                m += (1 - self.beta1) * gradient
                v *= self.beta2
                v += (1 - self.beta2) * gradient ** 2

                m_hat = m / bias1
                v_hat = v / bias2
                parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)
