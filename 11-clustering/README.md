# K-Means Clustering

## Overview
This project implements the K-Means clustering algorithm from scratch using Python and NumPy.
K-Means is an unsupervised machine learning algorithm that groups observations into clusters based on similarities between their features.
Unlike supervised learning algorithms, K-Means does not require target labels during training.

## Mathematical Foundation

### 1. Euclidean Distance
K-Means assigns each observation to its nearest centroid using Euclidean distance.

\[
d(x,c)=\sqrt{\sum_{j=1}^{n}(x_j-c_j)^2}
\]
Where:
- \(x\) represents an observation.
- \(c\) represents a cluster centroid.
- \(n\) represents the number of features.

### 2. Centroid Calculation
After assigning observations to clusters, K-Means recalculates each centroid using the mean of all observations belonging to that cluster.

\[
c_k=\frac{1}{N_k}\sum_{i=1}^{N_k}x_i
\]
Where \(N_k\) represents the number of observations in cluster \(k\).

### 3. Within-Cluster Sum of Squares (WCSS)
The objective of K-Means is to minimize the sum of squared distances between observations and their assigned centroids.
\[
WCSS=\sum_{k=1}^{K}\sum_{x_i\in C_k}
\|x_i-c_k\|^2
\]

A smaller WCSS indicates more compact clusters.

## Implementation
The K-Means algorithm was implemented using NumPy without using Scikit-learn's clustering implementation.
The implementation includes:
- Feature standardization.
- Random centroid initialization.
- Euclidean distance calculation.
- Assigning observations to their nearest centroid.
- Updating centroids.
- Checking convergence.
- Calculating WCSS.
- Visualizing the resulting clusters.

## Dataset
A synthetic dataset containing 15 observations was created.
The two input features are:
- Study hours.
- Attendance percentage.
The algorithm was configured to identify three clusters.
No target labels were provided to the algorithm.

## Model Configuration
| Parameter | Value |
|---|---:|
| Number of clusters (K) | 3 |
| Maximum iterations | 100 |
| Random state | 42 |

## Results
**Number of clusters:** 3
**Iterations completed:** 2
**Final centroids (standardized feature space):**
\[
\begin{bmatrix}
0.0889 & 1.3324\\
-1.2448 & -0.4100\\
1.1558 & -0.9224
\end{bmatrix}
\]

**Within-Cluster Sum of Squares:**
`1.5620302016`

### Cluster Assignments
- Cluster 0: Five observations with higher study hours and higher attendance.
- Cluster 1: Five observations with lower study hours and lower attendance.
- Cluster 2: Five observations with higher study hours and lower attendance.

## Visualizations
The implementation generates three visualizations:
1. Original dataset.
2. Final clusters and centroids in standardized feature space.
3. Clustering assignments in the original feature scale.

## Observations and Limitations
The algorithm successfully divided the dataset into three clusters and converged after two iterations.
The resulting groups represent different combinations of study hours and attendance.
Feature standardization was used because the two features have different numerical scales.
The dataset is small and synthetic. The number of clusters was specified beforehand, and the results do not establish that three clusters would be appropriate for a real-world dataset.
K-Means can also be sensitive to initial centroid selection and the chosen number of clusters.

## Tools and Technologies
- Python
- NumPy
- Matplotlib

## Learning Objective

The objective of this implementation was to understand unsupervised learning, Euclidean distance, centroid initialization, cluster assignment, centroid updates, convergence, and WCSS through an independent implementation of K-Means.
