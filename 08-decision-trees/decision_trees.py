import numpy as np
import matplotlib.pyplot as plt
# 1. DATASET
# Features:
# Study hours and attendance percentage
# Class 0 = Fail
# Class 1 = Pass
X_train = np.array([
    [1, 50],
    [2, 55],
    [2, 60],
    [3, 65],
    [3, 70],
    [4, 75],
    [5, 80],
    [6, 85],
    [7, 90],
    [8, 95]
], dtype=float)
y_train = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
X_test = np.array([
    [2, 55],
    [4, 72],
    [6, 85],
    [7, 90]
], dtype=float)
y_test = np.array([0, 0, 1, 1])
# 2. GINI IMPURITY
def gini_impurity(y):
    if len(y) == 0:
        return 0
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    return 1 - np.sum(probabilities ** 2)
# 3. FIND BEST SPLIT
def best_split(X, y):
    best_feature = None
    best_threshold = None
    best_gini = float("inf")
    for feature in range(X.shape[1]):
        thresholds = np.unique(X[:, feature])
        for threshold in thresholds:
            left_mask = X[:, feature] <= threshold
            right_mask = X[:, feature] > threshold
            y_left = y[left_mask]
            y_right = y[right_mask]
            if len(y_left) == 0 or len(y_right) == 0:
                continue
            weighted_gini = (
                len(y_left) / len(y) * gini_impurity(y_left)
                + len(y_right) / len(y) * gini_impurity(y_right)
            )
            if weighted_gini < best_gini:

                best_gini = weighted_gini
                best_feature = feature
                best_threshold = threshold
    return best_feature, best_threshold
# 4. BUILD DECISION TREE
def build_tree(X, y, depth=0, max_depth=3):
    classes, counts = np.unique(y, return_counts=True)
    # Stop when node contains one class
    if len(classes) == 1:
        return int(classes[0])
    # Stop when maximum depth is reached
    if depth >= max_depth:
        return int(classes[np.argmax(counts)])
    feature, threshold = best_split(X, y)
    if feature is None:
        return int(classes[np.argmax(counts)])
    left_mask = X[:, feature] <= threshold
    right_mask = X[:, feature] > threshold
    left_subtree = build_tree(
        X[left_mask],
        y[left_mask],
        depth + 1,
        max_depth
    )
    right_subtree = build_tree(
        X[right_mask],
        y[right_mask],
        depth + 1,
        max_depth
    )
    return {
        "feature": feature,
        "threshold": threshold,
        "left": left_subtree,
        "right": right_subtree
    }
# 5. PREDICTION
def predict_tree(tree, x):
    if not isinstance(tree, dict):
        return tree
    feature = tree["feature"]
    threshold = tree["threshold"]
    if x[feature] <= threshold:
        return predict_tree(tree["left"], x)
    return predict_tree(tree["right"], x)
# 6. TRAIN MODEL
tree = build_tree(X_train, y_train, max_depth=3)
# 7. TEST MODEL
predictions = np.array([
    predict_tree(tree, x)
    for x in X_test
])
accuracy = np.mean(predictions == y_test) * 100
print("DECISION TREE STRUCTURE")
print(tree)
print("\nACTUAL LABELS:   ", y_test)
print("PREDICTED LABELS:", predictions)
print("\nAccuracy:", accuracy, "%")
# 8. VISUALIZE TRAINING DATA
plt.figure(figsize=(8, 6))
for cls, label in [(0, "Fail"), (1, "Pass")]:
    mask = y_train == cls
    plt.scatter(
        X_train[mask, 0],
        X_train[mask, 1],
        label=label,
        s=80
    )
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Training Dataset")
plt.legend()
plt.grid(True)
plt.show()
# 9. VISUALIZE DECISION BOUNDARY
x_min = X_train[:, 0].min() - 1
x_max = X_train[:, 0].max() + 1
y_min = X_train[:, 1].min() - 5
y_max = X_train[:, 1].max() + 5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)
grid_points = np.c_[xx.ravel(), yy.ravel()]
grid_predictions = np.array([
    predict_tree(tree, point)
    for point in grid_points
])
Z = grid_predictions.reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.3,
    levels=[-0.5, 0.5, 1.5]
)
for cls, label in [(0, "Fail"), (1, "Pass")]:
    mask = y_train == cls
    plt.scatter(
        X_train[mask, 0],
        X_train[mask, 1],
        label=label,
        s=80,
        edgecolors="black"
    )
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Decision Tree Decision Boundary")
plt.legend()
plt.grid(True)
plt.show()
# 10. VISUALIZE TEST PREDICTIONS
plt.figure(figsize=(8, 6))
for cls, label in [(0, "Fail"), (1, "Pass")]:
    mask = predictions == cls
    plt.scatter(
        X_test[mask, 0],
        X_test[mask, 1],
        label=f"Predicted {label}",
        s=100,
        marker="X"
    )
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Decision Tree Test Predictions")
plt.legend()
plt.grid(True)
plt.show()
