import numpy as np
import matplotlib.pyplot as plt
# Dataset containing two features
# Feature 1: Study hours
# Feature 2: Attendance percentage
X = np.array([
    [1, 40],
    [2, 45],
    [1.5, 50],
    [2.5, 48],
    [3, 55],
    [6, 75],
    [7, 80],
    [6.5, 85],
    [8, 90],
    [7.5, 78],
    [10, 30],
    [11, 35],
    [10.5, 40],
    [12, 38],
    [11.5, 45]
], dtype=float)
# Standardize the dataset
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_scaled = (X - X_mean) / X_std
# K-Means parameters
k = 3
max_iterations = 100
random_state = 42
# Initialize random centroids
rng = np.random.default_rng(random_state)
random_indices = rng.choice(len(X_scaled), size=k, replace=False)
centroids = X_scaled[random_indices].copy()
# Store cluster assignments
labels = np.zeros(len(X_scaled), dtype=int)
# K-Means algorithm
for iteration in range(max_iterations):
    # Calculate distances from each point to each centroid
    distances = np.zeros((len(X_scaled), k))
    for i in range(k):
        distances[:, i] = np.linalg.norm(
            X_scaled - centroids[i],
            axis=1
        )
    # Assign each point to its nearest centroid
    new_labels = np.argmin(distances, axis=1)
    # Calculate new centroids
    new_centroids = np.zeros((k, X_scaled.shape[1]))
    for i in range(k):
        cluster_points = X_scaled[new_labels == i]
        if len(cluster_points) > 0:
            new_centroids[i] = np.mean(cluster_points, axis=0)
        else:
            new_centroids[i] = centroids[i]
    # Check whether centroids have stopped changing
    if np.allclose(centroids, new_centroids):
        labels = new_labels
        centroids = new_centroids
        break
    labels = new_labels
    centroids = new_centroids
# Calculate Within-Cluster Sum of Squares
wcss = 0
for i in range(k):
    cluster_points = X_scaled[labels == i]
    wcss += np.sum((cluster_points - centroids[i]) ** 2)
print("Number of clusters:", k)
print("Iterations completed:", iteration + 1)
print("\nFinal centroids:")
print(centroids)
print("\nCluster assignments:")
for i in range(len(X)):
    print(f"Point {X[i]} -> Cluster {labels[i]}")
print("\nWCSS:", wcss)
# Visualize the original dataset
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], s=80)
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Original Dataset")
plt.grid(True)
plt.show()
# Visualize the final clusters
plt.figure(figsize=(8, 6))
for i in range(k):
    cluster_points = X_scaled[labels == i]

    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        s=80,
        label=f"Cluster {i}"
    )
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    label="Centroids"
)
plt.xlabel("Standardized Study Hours")
plt.ylabel("Standardized Attendance")
plt.title("K-Means Clustering")
plt.legend()
plt.grid(True)
plt.show()
# Visualize the clustering assignments in original scale
plt.figure(figsize=(8, 6))
for i in range(k):
    cluster_points = X[labels == i]
    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        s=80,
        label=f"Cluster {i}"
    )
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("K-Means Clusters in Original Scale")
plt.legend()
plt.grid(True)
plt.show()
