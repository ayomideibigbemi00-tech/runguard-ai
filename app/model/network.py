"""NumPy-only feed-forward regressor with He initialization and Adam optimization."""
from __future__ import annotations

import itertools

import numpy as np


class DenseNetwork:
    """A small MLP for regression. Inputs must be scaled using training data only."""

    def __init__(self, input_size: int, hidden_size: int = 32, seed: int | None = None,
                 hidden_sizes: tuple[int, ...] | list[int] | None = None, l2: float = 1e-4):
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be positive")
        self.input_size = int(input_size)
        self.hidden_sizes = tuple(int(n) for n in (hidden_sizes or (hidden_size, max(8, hidden_size // 2))))
        if not self.hidden_sizes or any(n < 1 for n in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive layer sizes")
        self.l2 = float(l2)
        self.rng = np.random.default_rng(seed)
        sizes = (self.input_size, *self.hidden_sizes, 1)
        self.weights = [self.rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
                        for fan_in, fan_out in itertools.pairwise(sizes)]
        self.biases = [np.zeros((1, fan_out), dtype=np.float64) for fan_out in sizes[1:]]
        self._adam_m_w = [np.zeros_like(w) for w in self.weights]
        self._adam_v_w = [np.zeros_like(w) for w in self.weights]
        self._adam_m_b = [np.zeros_like(b) for b in self.biases]
        self._adam_v_b = [np.zeros_like(b) for b in self.biases]
        self._adam_step = 0
        self.loss_history: list[float] = []

    @staticmethod
    def _matrix(values, name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1) if name.startswith("y") else arr.reshape(1, -1)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be a finite one- or two-dimensional array")
        return arr

    def _forward(self, X: np.ndarray):
        activations = [X]
        preactivations = []
        a = X
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = a @ w + b
            preactivations.append(z)
            a = np.maximum(z, 0.0)
            activations.append(a)
        output = a @ self.weights[-1] + self.biases[-1]
        preactivations.append(output)
        activations.append(output)
        return activations, preactivations

    def _loss(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = self._forward(X)[0][-1]
        return float(np.mean((pred - y) ** 2) + self.l2 * sum(float(np.sum(w * w)) for w in self.weights))

    def _update(self, X: np.ndarray, y: np.ndarray, learning_rate: float) -> None:
        activations, preacts = self._forward(X)
        n = max(1, len(X))
        delta = (2.0 / n) * (activations[-1] - y)
        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)
        for layer in range(len(self.weights) - 1, -1, -1):
            grad_w[layer] = activations[layer].T @ delta + 2.0 * self.l2 * self.weights[layer]
            grad_b[layer] = np.sum(delta, axis=0, keepdims=True)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * (preacts[layer - 1] > 0.0)
        # Global gradient clipping keeps unusually volatile crypto returns from exploding updates.
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grad_w + grad_b))
        if norm > 5.0:
            scale = 5.0 / (norm + 1e-12)
            grad_w = [g * scale for g in grad_w]
            grad_b = [g * scale for g in grad_b]
        self._adam_step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.weights)):
            self._adam_m_w[i] = beta1 * self._adam_m_w[i] + (1 - beta1) * grad_w[i]
            self._adam_v_w[i] = beta2 * self._adam_v_w[i] + (1 - beta2) * (grad_w[i] ** 2)
            self._adam_m_b[i] = beta1 * self._adam_m_b[i] + (1 - beta1) * grad_b[i]
            self._adam_v_b[i] = beta2 * self._adam_v_b[i] + (1 - beta2) * (grad_b[i] ** 2)
            mw = self._adam_m_w[i] / (1 - beta1 ** self._adam_step)
            vw = self._adam_v_w[i] / (1 - beta2 ** self._adam_step)
            mb = self._adam_m_b[i] / (1 - beta1 ** self._adam_step)
            vb = self._adam_v_b[i] / (1 - beta2 ** self._adam_step)
            self.weights[i] -= learning_rate * mw / (np.sqrt(vw) + eps)
            self.biases[i] -= learning_rate * mb / (np.sqrt(vb) + eps)

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs: int = 200,
            learning_rate: float = 0.001, patience: int = 25, batch_size: int = 32):
        X = self._matrix(X_train, "X")
        y = self._matrix(y_train, "y")
        if y.shape[0] != X.shape[0] or y.shape[1] != 1 or X.shape[1] != self.input_size:
            raise ValueError("Training arrays have incompatible shapes")
        if len(X) < 2:
            raise ValueError("At least two training rows are required")
        if X_val is not None and y_val is not None:
            Xv = self._matrix(X_val, "X_val")
            yv = self._matrix(y_val, "y_val")
            if Xv.shape[1] != self.input_size or yv.shape != (len(Xv), 1):
                raise ValueError("Validation arrays have incompatible shapes")
        else:
            Xv = yv = None
        epochs = max(1, int(epochs))
        batch_size = max(1, min(int(batch_size), len(X)))
        patience = max(1, int(patience))
        best_loss = float("inf")
        best_params = None
        stale = 0
        self.loss_history = []
        for _ in range(epochs):
            order = self.rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start:start + batch_size]
                self._update(X[idx], y[idx], learning_rate)
            metric = self._loss(Xv, yv) if Xv is not None else self._loss(X, y)
            self.loss_history.append(metric)
            if metric < best_loss - 1e-10:
                best_loss = metric
                best_params = ([w.copy() for w in self.weights], [b.copy() for b in self.biases])
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_params is not None:
            self.weights, self.biases = best_params
        return self

    def predict(self, X) -> np.ndarray:
        arr = self._matrix(X, "X")
        if arr.shape[1] != self.input_size:
            raise ValueError(f"Expected {self.input_size} features, received {arr.shape[1]}")
        return self._forward(arr)[0][-1].reshape(-1)


class NeuralNetwork(DenseNetwork):
    """Compatibility wrapper used by the app's prediction and backtest services."""
    def __init__(self, input_size, hidden_size=32, output_size=1, learning_rate=0.001, seed=7):
        if output_size != 1:
            raise ValueError("This regression model supports one output")
        super().__init__(input_size=input_size, hidden_size=hidden_size, seed=seed)
        self.lr = learning_rate

    def train(self, X, y, epochs=200, X_val=None, y_val=None, patience=25, batch_size=32):
        return self.fit(X, y, X_val=X_val, y_val=y_val, epochs=epochs,
                        learning_rate=self.lr, patience=patience, batch_size=batch_size)
