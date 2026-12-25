import numpy as np
class KNN:
    def __init__(self, k=3):
        self.k = k
    def fit(self, X, y):
        self.X, self.y = X, y         
    def predict(self, X):
        results = []
        for point in X:
            distances = np.sqrt(np.sum((self.X - point) ** 2, axis=1))  
            nearest = np.argsort(distances)[:self.k]                    
            results.append(np.bincount(self.y[nearest]).argmax())    
        return np.array(results)