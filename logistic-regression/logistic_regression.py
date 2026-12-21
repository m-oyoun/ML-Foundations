import numpy as np
import matplotlib.pyplot as plt
# 1. Dataset
X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
# 2. Standardize features
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_scaled = (X - X_mean) / X_std
# 3. Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
# 4. Initialize parameters
n = len(X)
w = np.zeros(1)
b = 0
learning_rate = 0.1
epochs = 10000
# 5. Training using gradient descent
for epoch in range(epochs):
    # Calculate probabilities
    z = np.dot(X_scaled, w) + b
    y_pred = sigmoid(z)
    # Binary cross-entropy loss
    epsilon = 1e-15
    y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(
        y * np.log(y_pred_clipped)
        + (1 - y) * np.log(1 - y_pred_clipped)
    )
    # Calculate gradients
    dw = np.dot(X_scaled.T, (y_pred - y)) / n
    db = np.sum(y_pred - y) / n
    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.6f}")
# 6. Final predictions
probabilities = sigmoid(np.dot(X_scaled, w) + b)
predictions = (probabilities >= 0.5).astype(int)
# 7. Evaluation
accuracy = np.mean(predictions == y) * 100
print("\nTraining Complete!")
print("Weight:", w)
print("Bias:", b)
print("Probabilities:", probabilities.flatten())
print("Predictions:", predictions)
print("Actual:", y)
print("Accuracy:", accuracy, "%")
# 8. Visualization
X_plot = np.linspace(1, 8, 100).reshape(-1, 1)
X_plot_scaled = (X_plot - X_mean) / X_std

probability_curve = sigmoid(
    np.dot(X_plot_scaled, w) + b
)
plt.scatter(X, y, label="Actual Data")
plt.plot(X_plot, probability_curve, label="Predicted Probability")
plt.axhline(y=0.5, linestyle="--", label="Decision Threshold")
plt.xlabel("Study Hours")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression from Scratch")
plt.legend()
plt.grid(True)
plt.show()
