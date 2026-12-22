import numpy as np
import matplotlib.pyplot as plt
# Dataset
# Features: Study hours, Attendance (%)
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
# Standardize features
X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)
X_scaled = (X - X_mean) / X_std
# Calculate Euclidean distance
def euclidean_distance(point1, point2):
    return np.linalg.norm(point1 - point2)
# Calculate average linkage distance between two clusters
def average_linkage(cluster1, cluster2):
    distances = []
    for point1 in cluster1:
        for point2 in cluster2:
            distances.append(
                euclidean_distance(point1, point2)
            )

    return np.mean(distances)
# Start with every observation in its own cluster
clusters = [[i] for i in range(len(X_scaled))]
# Store merge information
merge_history = []
# Continue merging until 3 clusters remain
target_clusters = 3
cluster_members = {
    i: [i] for i in range(len(X_scaled))
}
while len(clusters) > target_clusters:
    minimum_distance = float("inf")
    merge_indices = None
    # Find the two closest clusters
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            cluster1 = X_scaled[clusters[i]]
            cluster2 = X_scaled[clusters[j]]

            distance = average_linkage(
                cluster1, cluster2
            )
            if distance < minimum_distance:
                minimum_distance = distance
                merge_indices = (i, j)

    i, j = merge_indices
    # Merge the selected clusters
    merged_cluster = clusters[i] + clusters[j]
    merge_history.append({
        "cluster1": clusters[i].copy(),
        "cluster2": clusters[j].copy(),
        "distance": minimum_distance
    })
    clusters.pop(j)
    clusters.pop(i)
    clusters.append(merged_cluster)
# Assign cluster labels
labels = np.zeros(len(X_scaled), dtype=int)
for cluster_id, cluster in enumerate(clusters):
    for point_index in cluster:
        labels[point_index] = cluster_id
# Print results
print("Number of final clusters:", len(clusters))
print("\nFinal clusters:")
for cluster_id, cluster in enumerate(clusters):
    print(f"Cluster {cluster_id}:")
    for point_index in cluster:
        print(X[point_index])

print("\nMerge history:")
for step, merge in enumerate(merge_history, start=1):
    print(
        f"Step {step}: "
        f"{merge['cluster1']} + {merge['cluster2']} "
        f"-> Distance: {merge['distance']:.4f}"
    )
# Visualize original dataset
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], s=80)
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Original Dataset")
plt.grid(True)
plt.show()
# Visualize final clusters
plt.figure(figsize=(8, 6))
for cluster_id in range(target_clusters):
    cluster_points = X[labels == cluster_id]
    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        s=80,
        label=f"Cluster {cluster_id}"
    )
plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Hierarchical Clustering")
plt.legend()
plt.grid(True)
plt.show()
# Visualize dendrogram using SciPy

# Visualize complete dendrogram using SciPy
from scipy.cluster.hierarchy import dendrogram
all_clusters = [[i] for i in range(len(X_scaled))]
cluster_members = {
    i: [i] for i in range(len(X_scaled))
}
linkage_matrix = []
while len(all_clusters) > 1:
    minimum_distance = float("inf")
    merge_indices = None
    for i in range(len(all_clusters)):
        for j in range(i + 1, len(all_clusters)):
            cluster1 = X_scaled[all_clusters[i]]
            cluster2 = X_scaled[all_clusters[j]]
            distance = average_linkage(cluster1, cluster2)
            if distance < minimum_distance:
                minimum_distance = distance
                merge_indices = (i, j)
    i, j = merge_indices
    cluster1 = all_clusters[i]
    cluster2 = all_clusters[j]
    id1 = next(
        key for key, value in cluster_members.items()
        if value == cluster1
    )
    id2 = next(
        key for key, value in cluster_members.items()
        if value == cluster2
    )
    merged_cluster = cluster1 + cluster2
    new_id = len(X_scaled) + len(linkage_matrix)
    linkage_matrix.append([
        id1,
        id2,
        minimum_distance,
        len(merged_cluster)
    ])
    cluster_members[new_id] = merged_cluster
    all_clusters.pop(j)
    all_clusters.pop(i)
    all_clusters.append(merged_cluster)
linkage_matrix = np.array(linkage_matrix)
plt.figure(figsize=(12, 6))
dendrogram(
    linkage_matrix,
    labels=np.arange(1, len(X_scaled) + 1)
)
plt.xlabel("Data Points")
plt.ylabel("Merge Distance")
plt.title("Hierarchical Clustering Dendrogram")
plt.grid(True)
plt.show()
