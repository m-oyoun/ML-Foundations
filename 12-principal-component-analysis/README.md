# Principal Component Analysis (PCA)

## Overview
This project implements Principal Component Analysis (PCA) from scratch using Python and NumPy.
PCA is an unsupervised dimensionality reduction technique that transforms a dataset into a smaller set of new features called principal components.
These components capture the maximum possible variance in the data while reducing the number of dimensions.

## Mathematical Foundation

### 1. Standardization
Before applying PCA, features are standardized to ensure that they contribute on comparable scales.
\[
Z=\frac{X-\mu}{\sigma}
\]
Where:
- \(X\) represents the original data.
- \(\mu\) represents the feature mean.
- \(\sigma\) represents the feature standard deviation.

### 2. Covariance Matrix
The covariance matrix describes how features vary together.
\[
C=\frac{1}{n-1}Z^TZ
\]

### 3. Eigenvalues and Eigenvectors
PCA calculates eigenvalues and eigenvectors of the covariance matrix.
\[
Cv=\lambda v
\]
- Eigenvectors represent the principal directions.
- Eigenvalues represent the amount of variance captured along those directions.
The eigenvectors are sorted according to their corresponding eigenvalues in descending order.

### 4. Explained Variance Ratio
The explained variance ratio measures how much of the total variance is captured by each principal component.
\[
EVR_i=\frac{\lambda_i}{\sum_j\lambda_j}
\]

### 5. Dimensionality Reduction
The standardized dataset is projected onto the selected principal components.
\[
Z_{\text{reduced}}=ZV_k
\]
Where \(V_k\) contains the eigenvectors corresponding to the largest eigenvalues.

## Implementation
PCA was implemented using NumPy without using Scikit-learn's PCA implementation.
The implementation includes:
- Feature standardization.
- Covariance matrix calculation.
- Eigenvalue and eigenvector calculation.
- Sorting principal components.
- Explained variance calculation.
- Cumulative explained variance calculation.
- Projection onto selected principal components.
- Visualization of explained variance.
- Visualization of the reduced dataset.

## Dataset
A synthetic dataset containing 12 observations and 3 features was created.
The features are:
- Study hours.
- Attendance percentage.
- Assignment marks.
All three features were standardized before applying PCA.

## Results
### Original and Reduced Dimensions
| Measurement | Result |
|---|---:|
| Original observations | 12 |
| Original features | 3 |
| Reduced features | 2 |
The dimensionality was reduced from 3 features to 2 features.

### Eigenvalues
\[
[3.25628154,\ 0.01548434,\ 0.00096139]
\]

### Explained Variance Ratio
| Component | Explained Variance |
|---|---:|
| PC1 | 99.4975% |
| PC2 | 0.4731% |
| PC3 | 0.0294% |

### Cumulative Explained Variance
| Components | Cumulative Variance |
|---|---:|
| PC1 | 99.4975% |
| PC1 + PC2 | 99.9706% |
| PC1 + PC2 + PC3 | 100% |
By retaining the first two principal components, approximately 99.9706% of the original variance was preserved.

## Visualizations
The implementation generates three visualizations:
1. Explained variance ratio for each principal component.
2. Cumulative explained variance.
3. Two-dimensional representation of the dataset after PCA.

## Observations and Limitations
The first principal component captured approximately 99.4975% of the total variance.
This indicates that the original features contain substantial shared information and are highly correlated.
By retaining two principal components, the dataset was reduced from three dimensions to two while preserving approximately 99.9706% of its variance.
PCA is sensitive to feature scaling and can lose information when components are discarded. It also produces new combinations of the original features, which may be less straightforward to interpret.
The experiment uses a small synthetic dataset, so further testing on larger datasets would be useful.

## Tools and Technologies
- Python
- NumPy
- Matplotlib

## Learning Objective

The objective of this implementation was to understand dimensionality reduction through covariance matrices, eigenvalues, eigenvectors, principal components, explained variance, and linear transformations.
