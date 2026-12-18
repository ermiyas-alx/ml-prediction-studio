"""Small feedforward network in pure NumPy (scikit-learn compatible: fits inside a Pipeline)."""
import numpy as np
from sklearn.base import BaseEstimator

_ACT = {
    "relu": (lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(float)),
    "tanh": (np.tanh, lambda a: 1 - a * a),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50))), lambda a: a * (1 - a)),
}


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class NeuralNet(BaseEstimator):
    def __init__(self, task="classification", hidden=(16,), activation="relu",
                 lr=0.01, epochs=200, batch_size=32, seed=42):
        self.task = task
        self.hidden = hidden
        self.activation = activation
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def _forward(self, X):
        act = _ACT[self.activation][0]
        A, last = [X], len(self.W_) - 1
        for i, (W, b) in enumerate(zip(self.W_, self.b_)):
            z = A[-1] @ W + b
            if i < last:
                A.append(act(z))
            else:
                A.append(_softmax(z) if self.task == "classification" else z)
        return A

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X, y = np.asarray(X, float), np.asarray(y)
        cls = self.task == "classification"
        if cls:
            self.classes_, idx = np.unique(y, return_inverse=True)
            T = np.eye(len(self.classes_))[idx]
        else:
            y = y.astype(float)
            self.mu_, self.sd_ = y.mean(), (y.std() or 1.0)
            T = ((y - self.mu_) / self.sd_)[:, None]
        sizes = [X.shape[1], *self.hidden, T.shape[1]]
        self.W_ = [rng.normal(0, np.sqrt(2.0 / a), (a, c)) for a, c in zip(sizes[:-1], sizes[1:])]
        self.b_ = [np.zeros(c) for c in sizes[1:]]
        dact, n = _ACT[self.activation][1], len(X)
        self.loss_curve_ = []
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                ix = order[s:s + self.batch_size]
                A = self._forward(X[ix])
                d = (A[-1] - T[ix]) / len(ix)  # softmax+CE and MSE share this gradient form
                for i in range(len(self.W_) - 1, -1, -1):
                    gW, gb = A[i].T @ d, d.sum(axis=0)
                    if i > 0:
                        d = (d @ self.W_[i].T) * dact(A[i])
                    self.W_[i] -= self.lr * gW
                    self.b_[i] -= self.lr * gb
            out = self._forward(X)[-1]
            loss = -np.mean(np.sum(T * np.log(out + 1e-12), axis=1)) if cls else np.mean((out - T) ** 2) / 2
            self.loss_curve_.append(float(loss))
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, float))[-1]

    def predict(self, X):
        out = self._forward(np.asarray(X, float))[-1]
        if self.task == "classification":
            return self.classes_[out.argmax(axis=1)]
        return out[:, 0] * self.sd_ + self.mu_
