import numpy as np
class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
    def fit(self, X, y):
        self.w, self.b = 0.0, 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            error = y - self.predict(X)
            self.loss_history.append(np.mean(error ** 2))
            self.w -= self.learning_rate * (-2 * np.mean(X * error))
            self.b -= self.learning_rate * (-2 * np.mean(error))
    def predict(self, X):
        return self.w * X + self.b
