# Linear Regression from Scratch

## Overview
This section implements Simple Linear Regression using Python and NumPy, without using Scikit-learn for the core algorithm.

The goal is to understand how a machine learning model learns its parameters through gradient descent.

## Mathematical Foundation

The model uses the equation:

\[
\hat{y}=wx+b
\]

Where:
- `w` = weight (slope)
- `b` = bias (intercept)
- `x` = input
- `ŷ` = predicted output

### Cost Function

Mean Squared Error (MSE) measures the average squared difference between actual and predicted values.

\[
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

### Gradient Descent

The model updates its weight and bias iteratively using gradients to reduce the cost function.

## Implementation

Implemented using:
- Python
- NumPy
- Matplotlib

The implementation includes:
- Training data and predictions
- MSE cost calculation
- Gradient calculation
- Weight and bias updates
- Training over multiple epochs
- MAE, MSE and R² evaluation
- Regression line visualization
- Training loss visualization

## Experiments

The implementation explores how different learning rates and epoch counts affect training.

Observations:
- A suitable learning rate allows the model to converge.
- A very small learning rate results in slower convergence.
- A very large learning rate can cause unstable training.
- Increasing the number of epochs gives the model more opportunities to improve its parameters.

## Results

Using a learning rate of `0.01` and `1000` epochs:

- Final weight: approximately `2.0039`
- Final bias: approximately `0.9860`
- Final MSE: approximately `0.0000357`
- R²: approximately `0.999996`

The model successfully learned a relationship close to the underlying equation:

\[
y=2x+1
\]

## Learning Outcome

This implementation helped develop an understanding of linear regression, cost functions, gradients, parameter updates, learning rates and model evaluation.
