import numpy as np
class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
        order = np.argsort(values)[::-1]               # biggest first
        self.components = vectors[:, order[:self.n_components]]
        self.all_ratios = values[order] / values.sum()
        return self
    def transform(self, X):
        return (X - self.mean) @ self.components