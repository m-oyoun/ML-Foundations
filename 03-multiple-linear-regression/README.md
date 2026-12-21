# Multiple Linear Regression from Scratch

## Overview
This section implements Multiple Linear Regression using Python and NumPy without relying on Scikit-learn for the core algorithm.
The goal is to understand how a model uses multiple input features to make predictions and how gradient descent optimizes its parameters.
## Mathematical Foundation
The model equation is:

\[
\hat{y}=w_1x_1+w_2x_2+\cdots+w_nx_n+b
\]

Where:
- \(x_i\) represents an input feature.
- \(w_i\) represents the corresponding weight.
- \(b\) represents the bias.
- \(\hat{y}\) represents the predicted output.
## Implementation
Implemented using:
- Python
- NumPy
- Matplotlib
The implementation includes:
- Multiple input features
- Weight and bias initialization
- Predictions using matrix multiplication
- Mean Squared Error (MSE)
- Gradient descent
- MAE, MSE and R² evaluation
- Training loss visualization
- Actual vs predicted visualization

## Feature Scaling Experiment
Two experiments were conducted.
### Without Feature Scaling
The original features had very different numerical ranges.
Training became unstable, resulting in numerical overflow and NaN values.

### With Standardization
Standardization was applied:

\[
X_{\text{scaled}}=\frac{X-\mu}{\sigma}
\]

This brought the features onto comparable scales and allowed gradient descent to train successfully.
## Results

Using a learning rate of `0.01` and `10000` epochs:

- MAE: approximately `0.2628`
- MSE: approximately `0.0856`
- R²: approximately `0.999996`

## Learning Outcomes
This implementation helped develop an understanding of:
- Multiple input features and their corresponding weights.
- Matrix multiplication in machine learning.
- Gradient descent with multiple parameters.
- Feature scaling and standardization.
- The effect of feature scales on optimization stability.
- Model evaluation using regression metrics.

## Limitations
The dataset contains only five observations and is artificially constructed for learning purposes. The high R² value should not be interpreted as evidence of real-world predictive performance.
