# Gaussian Naive Bayes From Scratch

## Overview
This project implements the Gaussian Naive Bayes classification algorithm from scratch using Python and NumPy.
The implementation explores probabilistic classification using Bayes' theorem and Gaussian probability distributions.

## Mathematical Foundation
Naive Bayes is based on Bayes' theorem:

\[
P(C|X)=\frac{P(X|C)P(C)}{P(X)}
\]

Where:

- \(P(C|X)\): Posterior probability of a class given the input features.
- \(P(X|C)\): Likelihood of the observed features given the class.
- \(P(C)\): Prior probability of the class.
- \(P(X)\): Evidence.

Gaussian Naive Bayes assumes that continuous features follow a Gaussian (normal) distribution within each class.
The Gaussian probability density function is:

\[
P(x|\mu,\sigma^2)=
\frac{1}{\sqrt{2\pi\sigma^2}}
e^{-\frac{(x-\mu)^2}{2\sigma^2}}
\]

The algorithm calculates the likelihood of each feature belonging to each class and combines these probabilities with the class prior.

## Implementation
The algorithm was implemented independently using NumPy.
The implementation includes:
1. Separating observations according to their class labels.
2. Calculating prior probabilities for each class.
3. Calculating feature means and variances.
4. Implementing the Gaussian probability density function.
5. Calculating class probabilities for new observations.
6. Predicting the class with the highest probability.
7. Evaluating predictions using accuracy.

## Dataset
A small synthetic dataset is used to demonstrate binary classification.

Two numerical features are included:
- Study hours.
- Attendance percentage.
The target variable represents two classes:
- Class 0: Fail.
- Class 1: Pass.
The dataset is divided into training and testing sets.

## Experimental Results
The model was trained using 10 observations, with 5 observations belonging to each class.

### Calculated Parameters

| Parameter | Class 0 | Class 1 |
|---|---:|---:|
| Prior probability | 0.5 | 0.5 |
| Mean | [2.2, 60] | [6, 85] |
| Variance | [0.56, 50] | [2, 50] |

### Predictions
| Test observation | Actual class | Predicted class |
|---|---:|---:|
| [2, 55] | 0 | 0 |
| [4, 72] | 0 | 1 |
| [6, 85] | 1 | 1 |
| [7, 90] | 1 | 1 |

### Accuracy
\[
Accuracy=\frac{3}{4}\times100=75\%
\]

The implementation correctly classified 3 out of 4 testing observations.
One observation was misclassified, demonstrating that even a working probabilistic classifier can make incorrect predictions.

## Key Concepts Explored
- Bayes' theorem.
- Prior and posterior probabilities.
- Gaussian probability distributions.
- Feature means and variances.
- Conditional independence assumption.
- Probabilistic classification.
- Training and testing data.
- Classification accuracy.

## Current Limitations
- The implementation assumes continuous features follow Gaussian distributions.
- The conditional independence assumption may not hold for real-world datasets.
- The current implementation uses a small synthetic dataset.
- Probability calculations use direct multiplication and may encounter numerical underflow on larger datasets.
- Performance on larger and more complex datasets has not yet been investigated.

## Future Improvements
- Test the implementation on real-world classification datasets.
- Investigate the effect of the independence assumption.
- Implement numerical stability using log probabilities.
- Compare results with Scikit-learn's GaussianNB.
- Conduct experiments with different dataset sizes and feature distributions.
## Tools and Technologies
- Python
- NumPy

## Objective

To understand the mathematical foundations of probabilistic classification and develop an independent implementation of Gaussian Naive Bayes.
