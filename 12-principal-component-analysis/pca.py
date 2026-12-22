import numpy as np
import matplotlib.pyplot as plt
# Dataset with three features
# Feature 1: Study hours
# Feature 2: Attendance percentage
# Feature 3: Assignment marks
X = np.array([
    [1, 40, 45],
    [2, 45, 50],
    [1.5, 50, 55],
    [2.5, 48, 52],
    [3, 55, 60],
    [4, 65, 68],
    [5, 70, 75],
    [6, 75, 80],
    [6.5, 80, 85],
    [7, 85, 90],
    [8, 90, 95],
    [5.5, 72, 78]
], dtype=float)
print("Original dataset shape:", X.shape)
# Step 1: Standardize the dataset
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
X_scaled = (X - mean) / std
# Step 2: Calculate covariance matrix
covariance_matrix = np.cov(X_scaled, rowvar=False)
print("\nCovariance Matrix:")
print(covariance_matrix)
# Step 3: Calculate eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
# Step 4: Sort eigenvalues and eigenvectors
sorted_indices = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_indices]
eigenvectors = eigenvectors[:, sorted_indices]
print("\nSorted Eigenvalues:")
print(eigenvalues)
print("\nSorted Eigenvectors:")
print(eigenvectors)
# Step 5: Calculate explained variance ratio
explained_variance_ratio = (
    eigenvalues / np.sum(eigenvalues)
)
print("\nExplained Variance Ratio:")
print(explained_variance_ratio)
print("\nCumulative Explained Variance:")
print(np.cumsum(explained_variance_ratio))
# Step 6: Select the first two principal components
n_components = 2
principal_components = eigenvectors[:, :n_components]
# Step 7: Project original standardized data
X_pca = np.dot(X_scaled, principal_components)
print("\nOriginal dataset shape:", X.shape)
print("Reduced dataset shape:", X_pca.shape)
print("\nReduced Dataset:")
print(X_pca)
# Step 8: Visualize explained variance
plt.figure(figsize=(8, 6))

plt.bar(
    range(1, len(explained_variance_ratio) + 1),
    explained_variance_ratio
)
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Explained Variance")
plt.xticks([1, 2, 3])
plt.grid(axis="y")
plt.show()
# Step 9: Visualize cumulative explained variance
plt.figure(figsize=(8, 6))
plt.plot(
    range(1, len(explained_variance_ratio) + 1),
    np.cumsum(explained_variance_ratio),
    marker="o"
)
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance")
plt.xticks([1, 2, 3])
plt.ylim(0, 1.05)
plt.grid(True)
plt.show()
# Step 10: Visualize reduced dataset
plt.figure(figsize=(8, 6))
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    s=80
)
for i in range(len(X_pca)):
    plt.annotate(
        str(i + 1),
        (X_pca[i, 0], X_pca[i, 1])
    )
plt.xlabel("First Principal Component")
plt.ylabel("Second Principal Component")
plt.title("Dataset After PCA")
plt.grid(True)
plt.show()
