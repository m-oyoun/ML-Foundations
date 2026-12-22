import numpy as np
import matplotlib.pyplot as plt
# Generate a classification dataset
np.random.seed(42)
class_0 = np.random.randn(50, 2) + np.array([0, 0])
class_1 = np.random.randn(50, 2) + np.array([3, 3])
X = np.vstack((class_0, class_1))
y = np.concatenate((np.zeros(50), np.ones(50))).astype(int)
# Shuffle and split the dataset
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]
split_index = int(0.8 * len(X))
X_train = X[:split_index]
y_train = y[:split_index]
X_test = X[split_index:]
y_test = y[split_index:]
# Standardize features using training data
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
# KNN prediction function
def knn_predict(X_train, y_train, X_test, k):
    predictions = []
    for point in X_test:
        distances = np.sqrt(np.sum((X_train - point) ** 2, axis=1))
        nearest_indices = np.argsort(distances)[:k]
        nearest_labels = y_train[nearest_indices]
        prediction = np.bincount(nearest_labels).argmax()
        predictions.append(prediction)

    return np.array(predictions)
# Accuracy function
def calculate_accuracy(actual, predicted):
    return np.mean(actual == predicted)
# K-Fold Cross-Validation
def cross_validation(X, y, k, folds=5):
    indices = np.arange(len(X))
    fold_indices = np.array_split(indices, folds)
    scores = []
    for i in range(folds):
        validation_indices = fold_indices[i]
        training_indices = np.concatenate([
            fold_indices[j]
            for j in range(folds)
            if j != i
        ])
        X_fold_train = X[training_indices]
        y_fold_train = y[training_indices]
        X_fold_validation = X[validation_indices]
        y_fold_validation = y[validation_indices]
        predictions = knn_predict(
            X_fold_train,
            y_fold_train,
            X_fold_validation,
            k
        )
        accuracy = calculate_accuracy(
            y_fold_validation,
            predictions
        )

        scores.append(accuracy)
    return np.array(scores)
# Grid Search
k_values = [1, 3, 5, 7, 9, 11, 13]
grid_results = []
print("GRID SEARCH RESULTS")
for k in k_values:
    scores = cross_validation(X_train, y_train, k)
    mean_accuracy = np.mean(scores)
    grid_results.append((k, mean_accuracy))
    print(
        f"K = {k}: "
        f"Fold Scores = {scores}, "
        f"Mean Accuracy = {mean_accuracy:.4f}"
    )
best_grid_k, best_grid_score = max(
    grid_results,
    key=lambda item: item[1]
)
print("\nBEST GRID SEARCH K:", best_grid_k)
print("BEST GRID SEARCH ACCURACY:", best_grid_score)
# Random Search
random_k_values = np.random.choice(
    np.arange(1, 16, 2),
    size=4,
    replace=False
)
random_results = []
print("\nRANDOM SEARCH RESULTS")
for k in random_k_values:
    scores = cross_validation(X_train, y_train, k)
    mean_accuracy = np.mean(scores)
    random_results.append((k, mean_accuracy))
    print(
        f"K = {k}: "
        f"Fold Scores = {scores}, "
        f"Mean Accuracy = {mean_accuracy:.4f}"
    )
best_random_k, best_random_score = max(
    random_results,
    key=lambda item: item[1]
)
print("\nBEST RANDOM SEARCH K:", best_random_k)
print("BEST RANDOM SEARCH ACCURACY:", best_random_score)
# Compare Grid Search and Random Search
if best_grid_score >= best_random_score:
    best_k = best_grid_k
    best_method = "Grid Search"
else:
    best_k = best_random_k
    best_method = "Random Search"
print("\nSELECTED CONFIGURATION")
print("Search Method:", best_method)
print("Best K:", best_k)
# Final testing using the selected hyperparameter
test_predictions = knn_predict(
    X_train,
    y_train,
    X_test,
    best_k
)
test_accuracy = calculate_accuracy(
    y_test,
    test_predictions
)
print("\nFINAL TEST RESULTS")
print("Actual Labels:   ", y_test)
print("Predicted Labels:", test_predictions)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
# Visualize Grid Search and Random Search
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
grid_k = [result[0] for result in grid_results]
grid_scores = [result[1] for result in grid_results]
plt.plot(grid_k, grid_scores, marker="o")
plt.title("Grid Search")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Mean Cross-Validation Accuracy")
plt.xticks(grid_k)
plt.grid()
plt.subplot(1, 2, 2)
random_k = [result[0] for result in random_results]
random_scores = [result[1] for result in random_results]
plt.bar(
    [str(k) for k in random_k],
    random_scores
)
plt.title("Random Search")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Mean Cross-Validation Accuracy")
plt.grid(axis="y")
plt.tight_layout()
plt.show()
