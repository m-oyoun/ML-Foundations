import numpy as np
class NaiveBayes:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.prior = np.array([np.mean(y == c) for c in self.classes])
        self.mean = np.array([X[y == c].mean(axis=0) for c in self.classes])
        self.var = np.array([X[y == c].var(axis=0) + 1e-9 for c in self.classes])
    def predict(self, X):
        results = []
        for x in X:
            logs = -0.5 * np.log(2 * np.pi * self.var) - (x - self.mean) ** 2 / (2 * self.var)
            scores = np.log(self.prior) + logs.sum(axis=1)
            results.append(self.classes[np.argmax(scores)])
        return np.array(results)