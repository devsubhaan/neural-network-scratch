import numpy as np
from pathlib import Path
from nn_scratch.activations import softmax

class Network:
    def __init__(self, layers: list):
        self.layers = layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params(self) -> list:
        out = []
        for layer in self.layers:
            for parameter, gradient in layer.params():
                out.append((parameter, gradient))
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(x), axis=1)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, *[p for p, _ in self.params()])

    def load(self, path: str) -> None:
        params = self.params()
        with np.load(path) as data:
            if len(data.files) != len(params):
                raise ValueError(f"{path} has {len(data.files)} arrays, network has {len(params)} parameters")
            for i, (p, _) in enumerate(params):
                saved = data[f"arr_{i}"]
                if saved.shape != p.shape:
                    raise ValueError(f"Parameter {i}: saved shape {saved.shape} != network shape {p.shape}")
                p[...] = saved
