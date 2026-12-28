# ML Foundations
## Overview
Core machine learning algorithms in Python and NumPy, with experiments, visualizations and comparisons against scikit-learn.
## Objectives
- Understand how each algorithm works by building its core logic.
- Test how settings such as learning rate, depth and K affect results.
- Compare results with scikit-learn.
- Evaluate models with suitable metrics.

## Contents
| Folder | Topic | Highlights |
|---|---|---|
| 01 | Mathematical foundations | Math behind the algorithms |
| 02 | Linear regression | Learning rate and epochs |
| 03 | Multiple linear regression | Feature scaling |
| 04 | Polynomial regression | Fitting curves |
| 05 | Logistic regression | Binary classification |
| 06 | K-nearest neighbors | Choosing K |
| 07 | Naive Bayes | Gaussian probabilities |
| 08 | Decision trees | Gini splits and depth |
| 09 | Random forests | Bootstrap and voting |
| 10 | Clustering | K-means and hierarchical |
| 11 | PCA | Dimensionality reduction |
| 12 | Neural networks | Backpropagation |
| 13 | Model evaluation | Precision, recall, ROC-AUC |
| 14 | Hyperparameter tuning | Cross-validation and search |

## Folder structure
Most folders contain `model.py` (the algorithm), `experiments.ipynb` (tests and graphs) and a `README.md`.

## Tools
- Python and NumPy
- Matplotlib for graphs
- scikit-learn for datasets, splitting and comparison
- SciPy for the dendrogram
- Jupyter notebooks in VS Code

## Setup
```
pip install numpy pandas matplotlib scikit-learn scipy ipykernel
```
Open a folder's `experiments.ipynb` and choose **Run All**.
## Limitations
Most datasets are synthetic and meant for learning, not real-world conclusions.
