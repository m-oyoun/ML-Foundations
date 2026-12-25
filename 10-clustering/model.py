import numpy as np
class KMeans:
    def __init__(self, k=3, max_iters=100, n_starts=10, seed=42):
        self.k, self.max_iters, self.n_starts, self.seed = k, max_iters, n_starts, seed
    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        self.wcss = float("inf")
        for _ in range(self.n_starts):                    # try several starts, keep the best
            centers = X[rng.choice(len(X), self.k, replace=False)]
            for _ in range(self.max_iters):
                labels = np.argmin(np.linalg.norm(X[:, None] - centers, axis=2), axis=1)
                new = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
                                for i in range(self.k)])
                if np.allclose(new, centers):
                    break
                centers = new
            wcss = np.sum((X - centers[labels]) ** 2)
            if wcss < self.wcss:
                self.wcss, self.labels, self.centers = wcss, labels, centers
        return self
def hierarchical(X, k=3):
    d = np.linalg.norm(X[:, None] - X, axis=2)            # all distances
    groups = [[i] for i in range(len(X))]                 # everyone starts alone
    while len(groups) > k:
        _, i, j = min((d[np.ix_(groups[i], groups[j])].mean(), i, j)
                      for i in range(len(groups)) for j in range(i + 1, len(groups)))
        groups[i] += groups.pop(j)                        # join the closest two
    labels = np.zeros(len(X), dtype=int)
    for n, g in enumerate(groups):
        labels[g] = n
    return labels