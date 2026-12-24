import numpy as np
class LogisticRegression:
    def __init__(self, learning_rate=0.1, epochs=10000):
        self.learning_rate = learning_rate
        self.epochs = epochs
    def predict_proba(self, X):
        z = np.dot(X, self.w) + self.b
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            p = self.predict_proba(X)
            safe = np.clip(p, 1e-15, 1 - 1e-15)
            self.loss_history.append(-np.mean(y * np.log(safe) + (1 - y) * np.log(1 - safe)))
            self.w -= self.learning_rate * np.dot(X.T, p - y) / len(y)
            self.b -= self.learning_rate * np.mean(p - y)
    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)