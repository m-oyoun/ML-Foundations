import numpy as np
def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p ** 2)
class DecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
    def fit(self, X, y):
        self.tree = self._build(X, y, 0)
    def _build(self, X, y, depth):
        majority = int(np.bincount(y).argmax())
        if depth >= self.max_depth or gini(y) == 0:
            return majority
        best, best_score = None, float("inf")
        for f in range(X.shape[1]):
            values = np.unique(X[:, f])
            for t in (values[:-1] + values[1:]) / 2:
                left = X[:, f] <= t
                score = (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / len(y)
                if score < best_score:
                    best, best_score = (f, t), score
        if best is None:
            return majority
        f, t = best
        left = X[:, f] <= t
        return (f, t, self._build(X[left], y[left], depth + 1),
                self._build(X[~left], y[~left], depth + 1))
    def predict(self, X):
        results = []
        for x in X:
            node = self.tree
            while isinstance(node, tuple):
                f, t, left, right = node
                node = left if x[f] <= t else right
            results.append(node)
        return np.array(results)