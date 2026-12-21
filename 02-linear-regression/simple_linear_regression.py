import numpy as np
import matplotlib.pyplot as plt
# 1. Training data
X = np.array([1, 2, 3, 4, 5])
y = np.array([3, 5, 7, 9, 11])
# 2. Initialize parameters
w = 0.0
b = 0.0
# 3. Training configuration
learning_rate = 0.01
epochs = 1000
n = len(X)
loss_history = []
# 4. Training loop
for epoch in range(epochs):
    # Make predictions
    y_pred = w * X + b
    # Calculate Mean Squared Error
    mse = np.mean((y - y_pred) ** 2)
    # Store loss for visualization
    loss_history.append(mse)
    # Calculate gradients
    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)
    # Update weight and bias
    w = w - learning_rate * dw
    b = b - learning_rate * db
    if epoch % 100 == 0:
        print(f"Epoch {epoch}: MSE = {mse:.6f}")
# 5. Final predictions
y_pred = w * X + b
# 6. Model evaluation
mae = np.mean(np.abs(y - y_pred))
mse = np.mean((y - y_pred) ** 2)
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - (ss_res / ss_tot)
# 7. Display results
print("\nTraining Complete!")
print("Final Weight:", w)
print("Final Bias:", b)
print("\nModel Evaluation")
print("MAE:", mae)
print("MSE:", mse)
print("R-squared:", r2)
# 8. Plot regression line
plt.figure(figsize=(7, 5))
plt.scatter(X, y, label="Actual Data")
plt.plot(X, y_pred, label="Regression Line")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(True)
plt.show()
# 9. Plot training loss
plt.figure(figsize=(7, 5))
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")
plt.title("Training Loss Over Time")
plt.grid(True)
plt.show()

