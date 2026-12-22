import numpy as np
import matplotlib.pyplot as plt
# Training dataset
# Features: Study hours, Attendance (%)
# Class -1 = Fail, Class 1 = Pass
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
y_train = np.array([-1, -1, -1, -1, -1, 1, 1, 1, 1, 1], dtype=float)
X_test = np.array([
    [2, 55],
    [4, 72],
    [6, 85],
    [7, 90]
], dtype=float)
y_test = np.array([-1, -1, 1, 1], dtype=float)
# Standardize features using training data
X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)
X_train_scaled = (X_train - X_mean) / X_std
X_test_scaled = (X_test - X_mean) / X_std
# Linear SVM parameters
learning_rate = 0.001
lambda_param = 0.01
epochs = 5000
n_samples, n_features = X_train_scaled.shape
weights = np.zeros(n_features)
bias = 0.0
# Train SVM using gradient descent
for epoch in range(epochs):
    for i in range(n_samples):
        condition = y_train[i] * (
            np.dot(X_train_scaled[i], weights) + bias
        )
        if condition >= 1:
            weights -= learning_rate * (2 * lambda_param * weights)
        else:
            weights -= learning_rate * (
                2 * lambda_param * weights
                - y_train[i] * X_train_scaled[i]
            )
            bias += learning_rate * y_train[i]
# Hinge loss calculation
def hinge_loss(X, y, weights, bias):
    scores = np.dot(X, weights) + bias
    losses = np.maximum(0, 1 - y * scores)
    return np.mean(losses) + lambda_param * np.dot(weights, weights)
# Prediction function
def predict(X):
    scores = np.dot(X, weights) + bias
    return np.where(scores >= 0, 1, -1)
# Generate predictions
predictions = predict(X_test_scaled)
accuracy = np.mean(predictions == y_test) * 100
print("Trained weights:", weights)
print("Trained bias:", bias)
print("Training hinge loss:", hinge_loss(
    X_train_scaled, y_train, weights, bias
))
print("\nActual labels:   ", y_test.astype(int))
print("Predicted labels:", predictions.astype(int))
print("Accuracy:", accuracy, "%")
# Visualize training dataset
plt.figure(figsize=(8, 6))
for cls, label in [(-1, "Fail"), (1, "Pass")]:
    mask = y_train == cls
    plt.scatter(
        X_train_scaled[mask, 0],
        X_train_scaled[mask, 1],
        label=label,
        s=80
    )
plt.xlabel("Standardized Study Hours")
plt.ylabel("Standardized Attendance")
plt.title("SVM Training Dataset")
plt.legend()
plt.grid(True)
plt.show()
# Visualize decision boundary and margins
plt.figure(figsize=(8, 6))
for cls, label in [(-1, "Fail"), (1, "Pass")]:
    mask = y_train == cls
    plt.scatter(
        X_train_scaled[mask, 0],
        X_train_scaled[mask, 1],
        label=label,
        s=80
    )
x_values = np.linspace(
    X_train_scaled[:, 0].min() - 0.5,
    X_train_scaled[:, 0].max() + 0.5,
    200
)
# Decision boundary: w1*x1 + w2*x2 + b = 0
if abs(weights[1]) > 1e-10:
    decision_boundary = (
        -weights[0] * x_values - bias
    ) / weights[1]
    upper_margin = (
        1 - weights[0] * x_values - bias
    ) / weights[1]
    lower_margin = (
        -1 - weights[0] * x_values - bias
    ) / weights[1]
    plt.plot(
        x_values, decision_boundary,
        label="Decision Boundary"
    )
    plt.plot(
        x_values, upper_margin,
        linestyle="--",
        label="Margin +1"
    )
    plt.plot(
        x_values, lower_margin,
        linestyle="--",
        label="Margin -1"
    )
plt.xlabel("Standardized Study Hours")
plt.ylabel("Standardized Attendance")
plt.title("SVM Decision Boundary and Margins")
plt.legend()
plt.grid(True)
plt.show()
# Visualize test predictions
plt.figure(figsize=(8, 6))
for cls, label in [(-1, "Fail"), (1, "Pass")]:
    mask = predictions == cls
    plt.scatter(
        X_test_scaled[mask, 0],
        X_test_scaled[mask, 1],
        label=f"Predicted {label}",
        marker="X",
        s=120
    )
plt.xlabel("Standardized Study Hours")
plt.ylabel("Standardized Attendance")
plt.title("SVM Test Predictions")
plt.legend()
plt.grid(True)
plt.show()
