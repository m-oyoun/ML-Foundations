# Clustering from Scratch
## Overview
K-means and hierarchical clustering in NumPy. Both find groups in data without any labels.

## How it works
**K-means**
1. Pick k points as starting centres.
2. Give every point to its nearest centre.
3. Move each centre to the average of its points.
4. Repeat until the centres stop moving. Several starts are tried and the best is kept.

**Hierarchical (average linkage)**
1. Start with every point as its own group.
2. Join the two closest groups.
3. Repeat until 3 groups remain.

## Data
150 synthetic points (study hours, attendance) generated around 3 centres, then standardized. Values are not clipped to real-world limits.

## Choosing k
| k | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| WCSS | 300.0 | 137.1 | 17.3 | 14.5 | 11.8 | 10.0 |
WCSS is the total squared distance to the centres. It drops sharply until k = 3, then slowly (the "elbow"), so k = 3.

## Results
- K-means WCSS: 17.28 (mine), 17.28 (scikit-learn).
- My hierarchical groups match scikit-learn's and my k-means groups (adjusted Rand score 1.0).

![Elbow](elbow.png)
![Clusters](clusters.png)
![Dendrogram](dendrogram.png)
The dendrogram is drawn with SciPy.

## Limitations
- k has to be chosen.
- These groups are well separated, so real data will be harder.
