# Clustering Algorithms

## Overview
This folder contains independent implementations of fundamental clustering algorithms using Python and NumPy.
Clustering is an unsupervised machine learning technique that groups observations based on similarities in their features.
Unlike supervised learning, clustering algorithms do not require predefined target labels.
The implementations in this folder include:
- K-Means Clustering
- Agglomerative Hierarchical Clustering

## 1. K-Means Clustering
### Overview
K-Means divides a dataset into a predefined number of clusters. Each observation is assigned to the cluster whose centroid is closest to it.
The algorithm repeatedly assigns observations to clusters and updates the centroids until convergence.

### Mathematical Foundation

**Euclidean Distance**
\[
d(x,c)=\sqrt{\sum_{j=1}^{n}(x_j-c_j)^2}
\]

**Centroid Update**
\[
c_k=\frac{1}{N_k}\sum_{i=1}^{N_k}x_i
\]

**Within-Cluster Sum of Squares (WCSS)**
\[
WCSS=\sum_{k=1}^{K}\sum_{x_i\in C_k}
\|x_i-c_k\|^2
\]
The objective is to minimize the total squared distance between observations and their assigned centroids.

### Implementation
The K-Means implementation includes:
- Feature standardization.
- Random centroid initialization.
- Euclidean distance calculation.
- Cluster assignment.
- Centroid updates.
- Convergence checking.
- WCSS calculation.
- Cluster visualization.

### Configuration
| Parameter | Value |
|---|---:|
| Number of clusters | 3 |
| Maximum iterations | 100 |
| Random state | 42 |

### Results
**Number of clusters:** 3
**Iterations completed:** 2
**Final WCSS:** 1.56203
The algorithm successfully divided the 15 observations into three groups:
- Cluster 0: Higher study hours and higher attendance.
- Cluster 1: Lower study hours and lower attendance.
- Cluster 2: Higher study hours and lower attendance.

## 2. Agglomerative Hierarchical Clustering

### Overview
Agglomerative Hierarchical Clustering is an unsupervised learning algorithm that builds clusters through a sequence of merging operations.
Initially, every observation is treated as an individual cluster. The algorithm repeatedly merges the two closest clusters until the desired number of clusters remains.
### Mathematical Foundation

**Euclidean Distance**
\[
d(x,y)=\sqrt{\sum_{j=1}^{n}(x_j-y_j)^2}
\]

**Average Linkage**
\[
D(A,B)=\frac{1}{|A||B|}
\sum_{x\in A}\sum_{y\in B}d(x,y)
\]

Average linkage calculates the average distance between every pair of observations belonging to two different clusters.
The algorithm selects the two clusters with the smallest average linkage distance and merges them.

### Implementation
The Hierarchical Clustering implementation includes:
- Feature standardization.
- Individual cluster initialization.
- Euclidean distance calculation.
- Average linkage calculation.
- Finding the closest clusters.
- Iterative cluster merging.
- Recording merge history.
- Final cluster visualization.
- Dendrogram visualization using SciPy.

### Configuration
| Parameter | Value |
|---|---:|
| Initial observations | 15 |
| Target clusters | 3 |
| Linkage method | Average |

### Results

**Number of final clusters:** 3
The algorithm performed 12 merging operations to reduce the original 15 individual clusters to three final clusters.
The resulting groups were:
- Cluster 0: Five observations with lower study hours and lower attendance.
- Cluster 1: Five observations with higher study hours and lower attendance.
- Cluster 2: Five observations with higher study hours and higher attendance.
The recorded merge distances increased as the algorithm progressively combined observations into larger clusters.

## Dataset
Both implementations use the same synthetic dataset containing 15 observations.
The two features are:
- Study hours.
- Attendance percentage.
Feature standardization is applied before clustering because the features have different numerical scales.

## Visualizations
The implementations generate visualizations to examine the clustering process and resulting groups.
**K-Means:**
1. Original dataset.
2. Final clusters and centroids in standardized feature space.
3. Final clusters in original feature space.
**Hierarchical Clustering:**
1. Original dataset.
2. Final cluster assignments.
3. Dendrogram showing the hierarchical merging process.

## Observations and Limitations
Both algorithms successfully divided the dataset into three groups.
However, they use different approaches:
- K-Means uses centroids and repeatedly updates cluster assignments.
- Hierarchical Clustering progressively merges existing clusters using a linkage criterion.

K-Means requires the number of clusters to be specified beforehand and can be sensitive to initial centroid selection.
Hierarchical Clustering provides a hierarchical view of the merging process but can become computationally expensive as dataset size increases.
Both experiments use a small synthetic dataset, so further testing on larger real-world datasets would be necessary to evaluate their practical performance.

## Tools and Technologies
- Python
- NumPy
- Matplotlib
- SciPy (dendrogram visualization)

## Learning Objective
The objective of these implementations was to understand unsupervised learning and explore two different approaches to clustering.
The experiments focus on distance calculations, centroid updates, cluster assignment, linkage methods, iterative merging, convergence, and dendrogram interpretation.
