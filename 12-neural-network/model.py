import numpy as np
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
class NeuralNetwork:
    def __init__(self, hidden=8, learning_rate=0.1, epochs=5000, seed=42):
        self.hidden, self.learning_rate, self.epochs, self.seed = hidden, learning_rate, epochs, seed
    def _forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(0, Z1)                      # ReLU
        return Z1, A1, sigmoid(A1 @ self.W2 + self.b2)
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        y = y.reshape(-1, 1)
        self.W1 = rng.standard_normal((X.shape[1], self.hidden)) * np.sqrt(2 / X.shape[1])
        self.W2 = rng.standard_normal((self.hidden, 1)) * np.sqrt(1 / self.hidden)
        self.b1, self.b2 = np.zeros(self.hidden), np.zeros(1)
        self.loss_history = []
        for _ in range(self.epochs):
            Z1, A1, p = self._forward(X)
            safe = np.clip(p, 1e-9, 1 - 1e-9)
            self.loss_history.append(-np.mean(y * np.log(safe) + (1 - y) * np.log(1 - safe)))
            d2 = (p - y) / len(X)                   # output blame
            d1 = (d2 @ self.W2.T) * (Z1 > 0)        # hidden blame
            self.W2 -= self.learning_rate * A1.T @ d2
            self.b2 -= self.learning_rate * d2.sum(axis=0)
            self.W1 -= self.learning_rate * X.T @ d1
            self.b1 -= self.learning_rate * d1.sum(axis=0)
        return self
    def predict(self, X):
        return (self._forward(X)[2] >= 0.5).astype(int).ravel()