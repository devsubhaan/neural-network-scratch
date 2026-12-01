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
from src.nn_scratch.data import load_mnist
from src.nn_scratch.plotting import plot_history

# python3 -m src.nn_scratch.training.train

def main():
    rng = np.random.default_rng(config.SEED)
    # tmp test values
    x_train, y_train, x_test, y_test = load_mnist()
    print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)

    n_classes = 10      
    y_onehot = one_hot(y_train, n_classes)   
    ytest_onehot = one_hot(y_test, n_classes)

    assert len(x_train) == len(y_train) == len(y_onehot)

    network = Network([Dense(784, config.HIDDEN, rng, init=xavier_init), ReLU(), 
    Dense(config.HIDDEN, n_classes, rng)])
    optimizer = SGD(learning_rate=config.LEARNING_RATE)

    probs = softmax(network.forward(x_train))
    print(f"Start loss: {categorical_cross_entropy(probs, y_onehot)}")

    plots = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    for epoch in range(config.EPOCHS):
        idx = rng.permutation(len(x_train))

        #loop through random batches
        for start in range(0, len(x_train), config.BATCH_SIZE):
            batch_idx = idx[start: start + config.BATCH_SIZE]
            x_batch = x_train[batch_idx]
            y_batch = y_onehot[batch_idx]

            logits = network.forward(x_batch)
            probs = softmax(logits)
            grad = categorical_cross_entropy_derivative(y_batch, probs)
            network.backward(grad)
            optimizer.step(network.layers)

        train_logits = network.forward(x_train)
        train_loss = categorical_cross_entropy(softmax(train_logits), y_onehot)
        train_acc = accuracy(train_logits, y_train)

        test_logits = network.forward(x_test)
        test_loss = categorical_cross_entropy(softmax(test_logits), ytest_onehot)
        test_acc = accuracy(test_logits, y_test)

        print(f"Epoch: {epoch}, Loss: {test_loss}, Accuracy {test_acc}")

        plots["train_loss"].append(train_loss)
        plots["test_loss"].append(test_loss)
        plots["train_acc"].append(train_acc)
        plots["test_acc"].append(test_acc)


    plot_history(plots)
if __name__ == "__main__":
    main()