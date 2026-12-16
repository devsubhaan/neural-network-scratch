import numpy as np
from sklearn.datasets import fetch_openml


def load_mnist():
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="liac-arff")
    X = X / 255.0 # Scale pixels down
    y = y.astype(int) # convert labels to integers
    return X[:60000], y[:60000], X[60000:], y[60000:] # split 60,000 to 10,000 testing/training