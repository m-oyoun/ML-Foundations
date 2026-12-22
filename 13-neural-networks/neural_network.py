import numpy as np
import matplotlib.pyplot as plt
# Generate a non-linear classification dataset
np.random.seed(42)
n_samples = 100
angles_inner = np.random.uniform(0, 2 * np.pi, n_samples // 2)
angles_outer = np.random.uniform(0, 2 * np.pi, n_samples // 2)
radii_inner = np.random.uniform(0.2, 0.7, n_samples // 2)
radii_outer = np.random.uniform(1.3, 1.8, n_samples // 2)
X_inner = np.column_stack((
    radii_inner * np.cos(angles_inner),
    radii_inner * np.sin(angles_inner)
))
X_outer = np.column_stack((
    radii_outer * np.cos(angles_outer),
    radii_outer * np.sin(angles_outer)
))
X = np.vstack((X_inner, X_outer))
y = np.concatenate((
    np.zeros(n_samples // 2),
    np.ones(n_samples // 2)
)).reshape(-1, 1)
# Split the dataset into training and testing data
inner_indices = np.random.permutation(n_samples // 2)
outer_indices = np.random.permutation(n_samples // 2) + n_samples // 2
train_indices = np.concatenate((inner_indices[:40], outer_indices[:40]))
test_indices = np.concatenate((inner_indices[40:], outer_indices[40:]))
np.random.shuffle(train_indices)
np.random.shuffle(test_indices)
X_train = X[train_indices]
y_train = y[train_indices]
X_test = X[test_indices]
y_test = y[test_indices]
# Standardize using training data
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
# Initialize neural network parameters
input_size = 2
hidden_size = 8
output_size = 1
np.random.seed(42)
W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * np.sqrt(1 / hidden_size)
b2 = np.zeros((1, output_size))
learning_rate = 0.03
epochs = 5000
loss_history = []
# Activation functions
def relu(Z):
    return np.maximum(0, Z)
def relu_derivative(Z):
    return (Z > 0).astype(float)
def sigmoid(Z):
    Z = np.clip(Z, -500, 500)
    return 1 / (1 + np.exp(-Z))
# Forward propagation
def forward_propagation(X, W1, b1, W2, b2):
    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)
    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)
    return Z1, A1, Z2, A2
# Binary cross-entropy loss
def calculate_loss(y, predictions):
    predictions = np.clip(predictions, 1e-9, 1 - 1e-9)
    loss = -np.mean(
        y * np.log(predictions) +
        (1 - y) * np.log(1 - predictions)
    )
    return loss
# Training the neural network
for epoch in range(epochs):
    # Forward propagation
    Z1, A1, Z2, A2 = forward_propagation(
        X_train, W1, b1, W2, b2
    )
    # Calculate loss
    loss = calculate_loss(y_train, A2)
    loss_history.append(loss)
    # Backpropagation
    m = X_train.shape[0]
    dZ2 = A2 - y_train
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = np.dot(X_train.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m
    # Gradient descent
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    if epoch % 500 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.6f}")
# Testing the neural network
_, _, _, test_predictions = forward_propagation(
    X_test, W1, b1, W2, b2
)
predicted_labels = (test_predictions >= 0.5).astype(int)
accuracy = np.mean(predicted_labels == y_test) * 100
print("\nACTUAL LABELS:")
print(y_test.flatten().astype(int))
print("\nPREDICTED LABELS:")
print(predicted_labels.flatten())
print("\nPREDICTED PROBABILITIES:")
print(test_predictions.flatten())
print(f"\nTest Accuracy: {accuracy:.2f}%")
# Create decision boundary
x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)
grid = np.c_[xx.ravel(), yy.ravel()]
_, _, _, grid_predictions = forward_propagation(
    grid, W1, b1, W2, b2
)
grid_predictions = (grid_predictions >= 0.5).astype(int)
grid_predictions = grid_predictions.reshape(xx.shape)
# Visualizations
plt.figure(figsize=(15, 4))
plt.subplot(1, 3, 1)
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train.flatten(), cmap="coolwarm")
plt.title("Training Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.subplot(1, 3, 2)
plt.plot(loss_history)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.subplot(1, 3, 3)
plt.contourf(xx, yy, grid_predictions, alpha=0.3, cmap="coolwarm")
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test.flatten(), cmap="coolwarm", edgecolors="black")
plt.title("Neural Network Decision Boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.tight_layout()
plt.show()
