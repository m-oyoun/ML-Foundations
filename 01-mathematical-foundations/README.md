# Mathematical Foundations
## Overview
The math used by the algorithms in this repo, with small NumPy examples in `experiments.ipynb`.
## Objectives
- Review the math behind each algorithm.
- Check each idea with a small calculation.

## Topics
| topic | idea | used in |
|---|---|---|
| Dot product, matrices | weighted sums | regression, neural networks |
| Distance | how far apart points are | KNN, clustering |
| Mean, variance | centre and spread | scaling, Naive Bayes |
| Gradient descent | step downhill to reduce error | regression, neural networks |
| Chain rule | derivative through several steps | backpropagation |
| Bayes' theorem | update a probability with evidence | Naive Bayes |
| Gaussian distribution | how usual a value is | Naive Bayes |
| Sigmoid | squeeze a number into 0 to 1 | logistic regression |
| Logarithms, cross-entropy | punish confident mistakes | logistic regression, neural networks |
| Gini impurity | how mixed a group is | decision trees |
| Eigenvalues, eigenvectors | main directions of variation | PCA |
| Covariance matrix | how features move together | PCA |

## Key formulas
**Dot product**
$$a \cdot b = \sum_i a_i b_i$$
**Gradient descent**
$$w \leftarrow w - \alpha \frac{dL}{dw}$$
**Bayes' theorem**
$$P(A|B) = \frac{P(B|A)P(A)}{P(B)}$$
**Sigmoid**
$$\sigma(z) = \frac{1}{1+e^{-z}}$$
**Cross-entropy**
$$L = -\frac{1}{n}\sum_i \left[y_i \log p_i + (1-y_i)\log(1-p_i)\right]$$
**Gini impurity**
$$Gini = 1 - \sum_i p_i^2$$

## Tools
Python, NumPy, Jupyter.
