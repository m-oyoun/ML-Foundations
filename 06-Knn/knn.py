import numpy as np
import matplotlib.pyplot as plt
# 1. Training dataset
X_train = np.array([
    [1.0, 1.0],
    [1.5, 2.0],
    [2.0, 1.5],
    [2.0, 2.5],
    [1.2, 2.8],
    [3.0, 2.0],
    [4.0, 4.0],
    [4.5, 5.0],
    [5.0, 4.0],
    [5.5, 5.5],
    [6.0, 4.5],
    [5.0, 6.0]
])
y_train = np.array([
    0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1
])
# 2. Test dataset
X_test = np.array([
    [2.2, 2.0],
    [2.5, 3.0],
    [4.2, 4.5],
    [5.2, 4.8]
])
y_test = np.array([0, 0, 1, 1])
# 3. Euclidean distance
def euclidean_distance(point1, point2):
    distance = np.sqrt(np.sum((point1 - point2) ** 2))

    return distance
# 4. KNN classifier
def knn_predict(X_train, y_train, new_point, k):
    if k < 1 or k > len(X_train):
        raise ValueError("K must be between 1 and the number of training samples.")
    distances = []
    for i in range(len(X_train)):
        distance = euclidean_distance(new_point, X_train[i])
        distances.append((distance, y_train[i]))
    # Sort by distance
    distances.sort(key=lambda x: x[0])
    # Select K nearest neighbours
    k_nearest = distances[:k]
    # Extract labels
    nearest_labels = [item[1] for item in k_nearest]
    # Majority voting
    labels, counts = np.unique(nearest_labels, return_counts=True)
    prediction = labels[np.argmax(counts)]
    return prediction, k_nearest
# 5. Predictions using K = 3
k = 3
predictions = []
for point in X_test:
    prediction, _ = knn_predict(
        X_train,
        y_train,
        point,
        k
    )
    predictions.append(prediction)
predictions = np.array(predictions)
# 6. Model evaluation
accuracy = np.mean(predictions == y_test) * 100
print("Actual Labels:    ", y_test)
print("Predicted Labels: ", predictions)
print("Accuracy:", accuracy, "%")
# 7. Predict a new point
new_point = np.array([2.8, 3.0])
prediction, neighbours = knn_predict(
    X_train,
    y_train,
    new_point,
    k
)
print("\nNew Point:", new_point)
print("Nearest Neighbours (distance, class):")
for neighbour in neighbours:
    print(neighbour)
print("Predicted Class:", prediction)
# 8. Experiment with different K values
print("\nEffect of Different K Values")
for k_value in [1, 3, 5, 7]:
    prediction, neighbours = knn_predict(
        X_train,
        y_train,
        new_point,
        k_value
    )
    labels = [item[1] for item in neighbours]
    print(f"\nK = {k_value}")
    print("Neighbour Labels:", labels)
    print("Prediction:", prediction)
# 9. Visualize training data and new point
plt.figure(figsize=(8, 6))
plt.scatter(
    X_train[y_train == 0, 0],
    X_train[y_train == 0, 1],
    color="blue",
    label="Class 0"
)
plt.scatter(
    X_train[y_train == 1, 0],
    X_train[y_train == 1, 1],
    color="red",
    label="Class 1"
)
plt.scatter(
    new_point[0],
    new_point[1],
    color="green",
    marker="*",
    s=250,
    label="New Point"
)
plt.title("K-Nearest Neighbors Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid()
plt.show()
