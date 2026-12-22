import numpy as np
import matplotlib.pyplot as plt
# Training dataset
# Features: Study hours, Attendance (%)
# Class 0 = Fail, Class 1 = Pass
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
# Calculate Gini impurity
def gini_impurity(y):
    if len(y) == 0:
        return 0

    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)

    return 1 - np.sum(probabilities ** 2)
# Find the best split
def best_split(X, y, feature_indices):
    best_feature = None
    best_threshold = None
    best_gini = float("inf")
    for feature in feature_indices:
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
# Build one decision tree
def build_tree(X, y, rng, depth=0, max_depth=3, max_features=1):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) == 1:
        return int(classes[0])
    if depth >= max_depth:
        return int(classes[np.argmax(counts)])
    # Randomly select features
    feature_indices = rng.choice(
        X.shape[1],
        size=min(max_features, X.shape[1]),
        replace=False
    )
    feature, threshold = best_split(X, y, feature_indices)
    if feature is None:
        return int(classes[np.argmax(counts)])
    left_mask = X[:, feature] <= threshold
    right_mask = X[:, feature] > threshold
    left_subtree = build_tree(
        X[left_mask], y[left_mask], rng,
        depth + 1, max_depth, max_features
    )
    right_subtree = build_tree(
        X[right_mask], y[right_mask], rng,
        depth + 1, max_depth, max_features
    )
    return {
        "feature": int(feature),
        "threshold": float(threshold),
        "left": left_subtree,
        "right": right_subtree
    }
# Predict using one decision tree
def predict_tree(tree, x):
    if not isinstance(tree, dict):
        return tree
    feature = tree["feature"]
    threshold = tree["threshold"]
    if x[feature] <= threshold:
        return predict_tree(tree["left"], x)

    return predict_tree(tree["right"], x)
# Train the random forest
def train_random_forest(
    X, y, n_trees=10, max_depth=3,
    max_features=1, random_state=42
):
    rng = np.random.default_rng(random_state)
    forest = []
    for i in range(n_trees):
        # Bootstrap sampling
        indices = rng.choice(
            len(X), size=len(X), replace=True
        )
        X_sample = X[indices]
        y_sample = y[indices]
        tree = build_tree(
            X_sample, y_sample, rng,
            max_depth=max_depth,
            max_features=max_features
        )
        forest.append(tree)
    return forest
# Predict using majority voting
def predict_random_forest(forest, x):
    tree_predictions = []
    for tree in forest:
        prediction = predict_tree(tree, x)
        tree_predictions.append(prediction)

    classes, counts = np.unique(
        tree_predictions, return_counts=True
    )
    return classes[np.argmax(counts)]
# Train model
forest = train_random_forest(
    X_train,
    y_train,
    n_trees=10,
    max_depth=3,
    max_features=1,
    random_state=42
)
# Generate predictions
predictions = np.array([
    predict_random_forest(forest, x)
    for x in X_test
])
accuracy = np.mean(predictions == y_test) * 100
print("Number of trees:", len(forest))
print("\nIndividual tree predictions:")
for i, tree in enumerate(forest):
    tree_predictions = [
        predict_tree(tree, x) for x in X_test
    ]
    print(f"Tree {i + 1}:", tree_predictions)
print("\nActual labels:   ", y_test)
print("Predicted labels:", predictions)
print("Accuracy:", accuracy, "%")
# Visualize training dataset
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
plt.title("Random Forest - Training Dataset")
plt.legend()
plt.grid(True)
plt.show()
# Visualize decision boundary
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
    predict_random_forest(forest, point)
    for point in grid_points
])
Z = grid_predictions.reshape(xx.shape)
plt.figure(figsize=(8, 6))
plt.contourf(
    xx, yy, Z,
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
plt.title("Random Forest Decision Boundary")
plt.legend()
plt.grid(True)
plt.show()
# Visualize test predictions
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
plt.title("Random Forest - Test Predictions")
plt.legend()
plt.grid(True)
plt.show()
