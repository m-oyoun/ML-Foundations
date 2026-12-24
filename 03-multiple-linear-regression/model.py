import numpy as np

class MultipleLinearRegression:
    def __init__(self, learning_rate=0.01, epochs=10000):
        self.learning_rate = learning_rate
        self.epochs = epochs
    def fit(self, X, y):
        n, features = X.shape
        self.w, self.b = np.zeros(features), 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            error = y - self.predict(X)
            self.loss_history.append(np.mean(error ** 2))
            self.w -= self.learning_rate * (-2 / n) * np.dot(X.T, error)
            self.b -= self.learning_rate * (-2 * np.mean(error))
    def predict(self, X):
        return np.dot(X, self.w) + self.b