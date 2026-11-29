import numpy as np
#from sklearn.datasets import fetch_openml
from src.nn_scratch.training import config
from src.nn_scratch.utils import one_hot
from src.nn_scratch.network import Network
from src.nn_scratch.layers import Dense, ReLU
from src.nn_scratch.optimizers import SGD
from src.nn_scratch.activations import softmax
from src.nn_scratch.initializers import xavier_init
from src.nn_scratch.losses import categorical_cross_entropy, categorical_cross_entropy_derivative
from src.nn_scratch.metrics import accuracy


def main():
    rng = np.random.default_rng(config.SEED)
    # Load MNIST set to test accuracy
    #X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)

    # tmp test values
    x = rng.standard_normal((200, 20))
    labels = rng.integers(0, 3, size=200)
    n_classes = 3

    x, labels = x[:20], labels[:20]        
    y_onehot = one_hot(labels, n_classes)   

    
    network = Network([Dense(20, config.HIDDEN, rng, init=xavier_init), ReLU(), 
    Dense(config.HIDDEN, n_classes, rng)])
    optimizer = SGD(learning_rate=config.LEARNING_RATE)

    probs = softmax(network.forward(x))
    print(f"Start loss: {categorical_cross_entropy(probs, y_onehot)}")

    for epoch in range(config.EPOCHS):
        idx = rng.permutation(len(x))

        #loop through random batches
        for start in range(0, len(x), config.BATCH_SIZE):
            batch_idx = idx[start: start + config.BATCH_SIZE]
            x_batch = x[batch_idx]
            y_batch = y_onehot[batch_idx]

            logits = network.forward(x_batch)
            probs = softmax(logits)
            grad = categorical_cross_entropy_derivative(y_batch, probs)
            network.backward(grad)
            optimizer.step(network.layers)

        logits = network.forward(x)
        loss = categorical_cross_entropy(softmax(logits), y_onehot)
        acc = accuracy(logits, labels) 
        print(f"Epoch: {epoch}, Loss: {loss}, Accuracy {acc}")

if __name__ == "__main__":
    main()