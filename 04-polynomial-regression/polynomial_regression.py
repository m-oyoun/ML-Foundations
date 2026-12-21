import numpy as np
import matplotlib.pyplot as plt
# 1. Training data
X = np.array([1, 2, 3, 4, 5, 6, 7, 8])
y = np.array([3, 6, 11, 18, 27, 38, 51, 66])
# 2. Create polynomial features
X_poly = np.column_stack((X, X**2))
# 3. Standardize polynomial features
X_mean = np.mean(X_poly, axis=0)
X_std = np.std(X_poly, axis=0)
X_scaled = (X_poly - X_mean) / X_std
# 4. Initialize parameters
w = np.zeros(2)
b = 0.0
# 5. Training configuration
learning_rate = 0.01
epochs = 10000
n = len(X)
loss_history = []
# 6. Training loop
for epoch in range(epochs):
    y_pred = np.dot(X_scaled, w) + b
    mse = np.mean((y - y_pred) ** 2)
    loss_history.append(mse)
    dw = (-2 / n) * np.dot(X_scaled.T, (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)
    w = w - learning_rate * dw
    b = b - learning_rate * db
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}: MSE = {mse:.6f}")
# 7. Final predictions
y_pred = np.dot(X_scaled, w) + b
# 8. Model evaluation
mae = np.mean(np.abs(y - y_pred))
mse = np.mean((y - y_pred) ** 2)
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - (ss_res / ss_tot)
print("\nTraining Complete!")
print("Weights:", w)
print("Bias:", b)
print("MAE:", mae)
print("MSE:", mse)
print("R-squared:", r2)
# 9. Plot regression curve
plt.figure(figsize=(7, 5))
plt.scatter(X, y, label="Actual Data")
X_smooth = np.linspace(min(X), max(X), 100)
X_smooth_poly = np.column_stack((
    X_smooth,
    X_smooth**2
))
X_smooth_scaled = (X_smooth_poly - X_mean) / X_std
y_smooth = np.dot(X_smooth_scaled, w) + b
plt.plot(X_smooth, y_smooth, label="Polynomial Regression")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomial Regression")
plt.legend()
plt.grid(True)
plt.show()
# 10. Plot training loss
plt.figure(figsize=(7, 5))
plt.plot(loss_history)
plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Training Loss")
plt.grid(True)
plt.show()
