import numpy as np
def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p ** 2)

class RandomForest:
    def __init__(self, n_trees=50, max_depth=3, max_features=1, seed=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
    def fit(self, X, y):
        self.rng = np.random.default_rng(self.seed)
        self.trees = []
        for _ in range(self.n_trees):
            rows = self.rng.integers(0, len(X), len(X))   # random students, repeats allowed
            self.trees.append(self._build(X[rows], y[rows], 0))
    def _build(self, X, y, depth):
        majority = int(np.bincount(y).argmax())
        if depth >= self.max_depth or gini(y) == 0:
            return majority
        best, best_score = None, float("inf")
        features = self.rng.choice(X.shape[1], self.max_features, replace=False)
        for f in features:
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
    def _one(self, node, x):
        while isinstance(node, tuple):
            f, t, left, right = node
            node = left if x[f] <= t else right
        return node
    def predict(self, X):
        return np.array([np.bincount([self._one(t, x) for t in self.trees]).argmax() for x in X])