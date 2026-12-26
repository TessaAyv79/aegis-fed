"""A small neural network (one hidden layer) in plain NumPy, so every gradient is visible and explainable."""
import numpy as np
from . import config as C

SHAPES = [(C.D, C.HIDDEN), (C.HIDDEN,), (C.HIDDEN,), (1,)]
SIZES = [int(np.prod(s)) for s in SHAPES]
P = sum(SIZES)


def init(seed=0):
    r = np.random.default_rng([seed, 99])
    return np.concatenate([r.normal(scale=0.25, size=SIZES[0]), np.zeros(SIZES[1]),
                           r.normal(scale=0.25, size=SIZES[2]), np.array([-1.5])])


def unpack(w):
    out, i = [], 0
    for s, n in zip(SHAPES, SIZES):
        out.append(w[i:i + n].reshape(s)); i += n
    return out


def score(w, X):
    W1, b1, W2, b2 = unpack(w)
    return np.tanh(X @ W1 + b1) @ W2 + b2[0]


def prob(w, X):
    return 1 / (1 + np.exp(-np.clip(score(w, X), -30, 30)))


def _back(w, X, y):
    W1, b1, W2, b2 = unpack(w)
    h = np.tanh(X @ W1 + b1)
    p = 1 / (1 + np.exp(-np.clip(h @ W2 + b2[0], -30, 30)))
    e = (p - y) * np.where(y == 1, C.POS_WEIGHT, 1.0)
    return h, e, (e[:, None] * W2) * (1 - h ** 2)


def grad(w, X, y):
    h, e, dh = _back(w, X, y)
    n = len(y)
    return np.concatenate([(X.T @ dh).ravel(), dh.sum(0), h.T @ e, [e.sum()]]) / n


def clipped_grad_sum(w, X, y, clip):
    """Sum of per-record gradients, each clipped to `clip`. This is what makes record-level DP possible."""
    h, e, dh = _back(w, X, y)
    # squared norm of each record's full gradient, in closed form (the layer-1 gradient is an outer product)
    sq = (X ** 2).sum(1) * (dh ** 2).sum(1) + (dh ** 2).sum(1) + e ** 2 * ((h ** 2).sum(1) + 1)
    f = np.minimum(1, clip / np.sqrt(sq + 1e-12))
    dh, e = dh * f[:, None], e * f
    return np.concatenate([(X.T @ dh).ravel(), dh.sum(0), h.T @ e, [e.sum()]])


def record_loss(w, X, y):
    p = np.clip(prob(w, X), 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_local(w, X, y, rng, epochs=C.LOCAL_EPOCHS, lr=C.LR):
    w = w.copy()
    for _ in range(epochs):
        p = rng.permutation(len(y))
        for s in range(0, len(y), C.BATCH):
            b = p[s:s + C.BATCH]
            w -= lr * grad(w, X[b], y[b])
    return w
