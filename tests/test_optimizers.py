import numpy as np
from nn_scratch.layers import Dense
from nn_scratch.optimizers import SGD, Adam

def test_sgd_step(rng):
    d = Dense(2, 2, rng)
    d.forward(np.ones((1, 2)))
    d.backward(np.ones((1, 2)))
    W_before = d.W.copy()
    SGD(learning_rate=0.1).step([d])
    np.testing.assert_allclose(d.W, W_before - 0.1 * d.dW)

def test_adam_first_step_moves_by_learning_rate(rng):
    # after bias correction, the first Adam step is lr * g / (|g| + eps) ~= lr * sign(g)
    d = Dense(2, 2, rng)
    d.forward(np.ones((1, 2)))
    d.backward(np.array([[1.0, -2.0]]))
    W_before = d.W.copy()
    Adam(learning_rate=0.01).step([d])
    np.testing.assert_allclose(d.W, W_before - 0.01 * np.sign(d.dW), atol=1e-6)


def test_adam_matches_reference(rng):
    # compare against a direct implementation of the formulas over several steps
    d = Dense(3, 2, rng)
    W = d.W.copy()
    m = np.zeros_like(W); v = np.zeros_like(W)
    opt = Adam(learning_rate=0.05)
    for t in range(1, 6):
        x = rng.standard_normal((4, 3))
        d.forward(x)
        d.backward(rng.standard_normal((4, 2)))
        g = d.dW.copy()
        opt.step([d])
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        W -= 0.05 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        np.testing.assert_allclose(d.W, W)


def test_adam_minimises_quadratic(rng):
    d = Dense(2, 1, rng)
    target = np.array([[3.0], [-1.0]])
    opt = Adam(learning_rate=0.1)
    for _ in range(500):
        d.dW = 2 * (d.W - target)  # gradient of ||W - target||^2
        d.db = np.zeros_like(d.b)
        opt.step([d])
    np.testing.assert_allclose(d.W, target, atol=1e-2)
