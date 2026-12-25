# PCA from Scratch
## Overview
PCA squeezes many features into fewer new ones while keeping most of the variation, built with NumPy.

## How it works
1. Standardize the features.
2. Find the covariance matrix (how features move together).
3. Get its eigenvectors (directions) and eigenvalues (how much variation each holds).
4. Keep the biggest directions and project the data onto them.

## Data
100 synthetic students with 3 related features: study hours, attendance and marks. Values are not clipped to real-world limits.

## Results
| component | share of variance |
|---|---|
| PC1 | 94.35% |
| PC2 | 4.15% |
| PC3 | 1.50% |
Keeping 2 of 3 components preserves 98.5% of the variance. My results match scikit-learn (signs of the components can differ).

![Variance](variance.png)
![PCA](pca.png)

## Limitations
- New features are harder to interpret.
- Only captures straight-line relationships.
- Tested only on synthetic data.
