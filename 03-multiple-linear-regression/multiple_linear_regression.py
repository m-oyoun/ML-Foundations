import numpy as np
import matplotlib.pyplot as plt
# 1. Training data
X = np.array([
    [1000, 2, 10],
    [1500, 3, 5],
    [2000, 4, 8],
    [2500, 4, 3],
    [3000, 5, 2]
])
y = np.array([200, 300, 400, 500, 600])
# 2. Feature scaling
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_scaled = (X - X_mean) / X_std
# 3. Initialize parameters
w = np.zeros(X.shape[1])
b = 0.0
# 4. Training configuration
learning_rate = 0.01
epochs = 10000
n = len(X)
loss_history = []
# 5. Training loop
for epoch in range(epochs):
    # Predictions
    y_pred = np.dot(X_scaled, w) + b
    # Calculate MSE
    mse = np.mean((y - y_pred) ** 2)
    loss_history.append(mse)
    # Calculate gradients
    dw = (-2 / n) * np.dot(X_scaled.T, (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)
    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}: MSE = {mse:.6f}")
# 6. Final predictions
y_pred = np.dot(X_scaled, w) + b
# 7. Model evaluation
mae = np.mean(np.abs(y - y_pred))
mse = np.mean((y - y_pred) ** 2)
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - (ss_res / ss_tot)
# 8. Display results
print("\nTraining Complete!")
print("Weights:", w)
print("Bias:", b)
print("\nModel Evaluation")
print("MAE:", mae)
print("MSE:", mse)
print("R-squared:", r2)
# 9. Plot training loss
plt.figure(figsize=(7, 5))
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Training Loss")
plt.grid(True)
plt.show()
# 10. Actual vs predicted
plt.figure(figsize=(7, 5))
plt.scatter(y, y_pred)
plt.plot([min(y), max(y)], [min(y), max(y)])
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted")
plt.grid(True)
plt.show()
