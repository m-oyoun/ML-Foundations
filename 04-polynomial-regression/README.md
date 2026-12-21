# Polynomial Regression from Scratch

## Overview
This project implements Polynomial Regression using Python and NumPy, without relying on machine learning libraries for model training.

Polynomial Regression is used to model nonlinear relationships by transforming input features into polynomial features such as \(x^2\), \(x^3\), etc.

## Mathematical Foundation
The model implemented in this project is:

\[
\hat{y}=w_1x+w_2x^2+b
\]

Unlike Simple Linear Regression, which fits a straight line, Polynomial Regression can fit curved relationships.

Although the predictions can be nonlinear with respect to the input, the model remains linear in its parameters (weights and bias).

## Dataset
A small synthetic dataset was created using the relationship:

\[
y=x^2+2
\]

The dataset contains eight observations.

## Implementation
The model was implemented using:

- NumPy for mathematical operations.
- Gradient Descent for parameter optimization.
- Mean Squared Error (MSE) as the cost function.
- Matplotlib for visualizing the regression curve and training loss.

### Polynomial Feature Transformation
The original input feature \(x\) was transformed into two features:

- \(x\)
- \(x^2\)

This allows the model to learn a quadratic relationship.

### Feature Scaling
Standardization was applied to the polynomial features before training.
This was necessary because the squared feature can have a significantly larger magnitude than the original feature.
Standardization helps make gradient descent more manageable.

### Model Training
The model was trained using gradient descent with:

- Learning rate: 0.01
- Epochs: 10,000
- Initial weights: Zero
- Initial bias: Zero

## Results
The training process showed a consistent decrease in Mean Squared Error.

Final evaluation:

| Metric | Result |
|---|---:|
| MAE | 0.01707 |
| MSE | 0.00038694 |
| R-squared | 0.99999913 |
The model achieved an excellent fit on the synthetic dataset.

## Key Learnings
Through this implementation, I learned:
- How Polynomial Regression extends Linear Regression.
- How polynomial features represent nonlinear relationships.
- How to implement gradient descent with multiple features.
- Why feature scaling is important for optimization.
- How to evaluate regression models using MAE, MSE and R-squared.
- How to visualize a nonlinear regression curve.

## Limitations
- The dataset is small and synthetically generated.
- The model was evaluated on the same dataset used for training.
- The results do not establish generalization to unseen or real-world data.
## Technologies Used
- Python
- NumPy
- Matplotlib
