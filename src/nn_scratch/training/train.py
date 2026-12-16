import numpy as np
import os
from nn_scratch.training import config
from nn_scratch.utils import one_hot
from nn_scratch.network import Network
from nn_scratch.layers import Dense, ReLU
from nn_scratch.optimizers import SGD, Adam
from nn_scratch.activations import softmax
from nn_scratch.initializers import xavier_init
from nn_scratch.losses import categorical_cross_entropy, categorical_cross_entropy_derivative
from nn_scratch.metrics import accuracy
from nn_scratch.data import load_mnist
from nn_scratch.plotting import plot_history

# python -m nn_scratch.training.train  (after: pip install -e .)

def main():
    rng = np.random.default_rng(config.SEED)

    x_train, y_train, x_test, y_test = load_mnist()
    print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

    n_classes = 10
    y_onehot = one_hot(y_train, n_classes)
    ytest_onehot = one_hot(y_test, n_classes)
    assert len(x_train) == len(y_train) == len(y_onehot)

    network = Network([Dense(784, config.HIDDEN, rng), ReLU(), 
                       Dense(config.HIDDEN, n_classes, rng, init=xavier_init)])

    # RETRAIN=True trains from fresh weights; False reuses saved weights if they exist
    loaded = os.path.exists(config.WEIGHTS_PATH) and not config.RETRAIN
    if loaded:
        network.load(config.WEIGHTS_PATH)
        print(f"Loaded saved weights from {config.WEIGHTS_PATH}")
    else:
        print("Training from scratch")

    optimizers = {"sgd": SGD, "adam": Adam}
    optimizer = optimizers[config.OPTIMIZER](learning_rate=config.LEARNING_RATE[config.OPTIMIZER])
    print(f"Optimizer: {config.OPTIMIZER} (lr={config.LEARNING_RATE[config.OPTIMIZER]})")

    probs = softmax(network.forward(x_train))
    print(f"Start loss: {categorical_cross_entropy(y_onehot, probs):.4f}")

    epochs = 0 if loaded else config.EPOCHS
    plots = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(epochs):
        idx = rng.permutation(len(x_train))

        for start in range(0, len(x_train), config.BATCH_SIZE):
            batch_idx = idx[start: start + config.BATCH_SIZE]
            x_batch = x_train[batch_idx]
            y_batch = y_onehot[batch_idx]

            probs = softmax(network.forward(x_batch))
            grad = categorical_cross_entropy_derivative(y_batch, probs)
            network.backward(grad)
            optimizer.step(network.layers)

        train_logits = network.forward(x_train)
        train_loss = categorical_cross_entropy(y_onehot, softmax(train_logits))
        train_acc = accuracy(train_logits, y_train)

        test_logits = network.forward(x_test)
        test_loss = categorical_cross_entropy(ytest_onehot, softmax(test_logits))
        test_acc = accuracy(test_logits, y_test)

        print(f"Epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"test loss {test_loss:.4f} acc {test_acc:.4f}")

        plots["train_loss"].append(train_loss)
        plots["test_loss"].append(test_loss)
        plots["train_acc"].append(train_acc)
        plots["test_acc"].append(test_acc)

    if epochs > 0:
        network.save(config.WEIGHTS_PATH)
        plot_history(plots)
    else:
        test_acc = accuracy(network.forward(x_test), y_test)
        print(f"Test accuracy of loaded weights: {test_acc:.4f}")


if __name__ == "__main__":
    main()