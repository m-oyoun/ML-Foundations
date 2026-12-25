import numpy as np
def knn_predict(X_train, y_train, X_new, k):
    d = np.linalg.norm(X_new[:, None] - X_train, axis=2)
    nearest = np.argsort(d, axis=1)[:, :k]
    return np.array([np.bincount(y_train[row]).argmax() for row in nearest])
def cross_validate(X, y, k, folds=5):
    parts = np.array_split(np.arange(len(X)), folds)
    results = []
    for i in range(folds):
        val = parts[i]
        train = np.concatenate([parts[j] for j in range(folds) if j != i])
        mu, sd = X[train].mean(axis=0), X[train].std(axis=0)    
        pred = knn_predict((X[train] - mu) / sd, y[train], (X[val] - mu) / sd, k)
        results.append(np.mean(pred == y[val]))
    return np.mean(results)
def search(X, y, k_values):
    results = {int(k): cross_validate(X, y, k) for k in k_values}
    return max(results, key=results.get), results