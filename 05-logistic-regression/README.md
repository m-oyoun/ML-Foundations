# Logistic Regression from Scratch

## Overview

This project implements Logistic Regression using Python and NumPy, without relying on machine learning libraries for model training.

Logistic Regression is a supervised machine learning algorithm used for classification problems. It predicts the probability that an observation belongs to a particular class.

## Mathematical Foundation
The model first calculates a linear combination:

\[
z=wX+b
\]

It then applies the Sigmoid function:

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

The sigmoid function converts the output into a probability between 0 and 1.

A threshold of 0.5 is used to convert probabilities into binary predictions:

- Probability >= 0.5: Class 1
- Probability < 0.5: Class 0

## Dataset
A small synthetic dataset was created to predict whether a student passes or fails based on study hours.

- Input feature: Study hours
- Class 0: Fail
- Class 1: Pass

## Implementation
The algorithm was implemented using:

- NumPy for mathematical operations.
- Sigmoid function for probability estimation.
- Gradient Descent for parameter optimization.
- Binary Cross-Entropy as the loss function.
- Matplotlib for visualization.

### Feature Scaling
Standardization was applied to the input feature before training to make optimization more manageable.

### Model Training
The model was trained using gradient descent with:

- Learning rate: 0.1
- Epochs: 10,000
- Initial weight: 0
- Initial bias: 0

## Results
The training loss decreased consistently throughout the optimization process.

| Metric | Result |
|---|---:|
| Final printed loss (epoch 9000) | 0.019796 |
| Training accuracy | 100% |

All eight training observations were classified correctly.

## Key Learnings
Through this implementation, I learned:

- How Logistic Regression performs binary classification.
- Why the Sigmoid function is used.
- How probabilities are converted into class predictions.
- How Binary Cross-Entropy measures classification error.
- How gradient descent optimizes model parameters.
- How to evaluate classification accuracy.

## Limitations
- The dataset contains only eight synthetic observations.
- Evaluation was performed on the training data.
- Training accuracy does not establish performance on unseen data.

## Technologies Used
- Python
- NumPy
- Matplotlib
