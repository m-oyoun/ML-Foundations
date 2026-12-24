import numpy as np
class PolynomialRegression:
    def __init__(self, degree=2, learning_rate=0.1, epochs=10000):
        self.degree = degree
        self.learning_rate = learning_rate
        self.epochs = epochs
    def _powers(self, X):
        return np.column_stack([X ** d for d in range(1, self.degree + 1)])
    def fit(self, X, y):
        P = self._powers(X)
        self.mu, self.sd = P.mean(axis=0), P.std(axis=0)
        P = (P - self.mu) / self.sd
        self.w, self.b = np.zeros(self.degree), 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            error = y - (P @ self.w + self.b)
            self.loss_history.append(np.mean(error ** 2))
            self.w -= self.learning_rate * (-2 / len(y)) * (P.T @ error)
            self.b -= self.learning_rate * (-2 * np.mean(error))
    def predict(self, X):
        P = (self._powers(X) - self.mu) / self.sd
        return P @ self.w + self.b
