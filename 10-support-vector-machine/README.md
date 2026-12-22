# Support Vector Machine (SVM)

## Overview
This project implements a Linear Support Vector Machine (SVM) from scratch using Python and NumPy.
SVM is a supervised machine learning algorithm primarily used for classification. Its objective is to find a decision boundary that separates different classes while maximizing the margin between them.

## Mathematical Foundation

### 1. Decision Boundary
A linear SVM uses the following equation:
\[
w^Tx+b=0
\]

Where:
- \(w\) represents the weight vector.
- \(x\) represents the input features.
- \(b\) represents the bias.
The sign of the decision function determines the predicted class.

### 2. Margin
SVM attempts to maximize the distance between the decision boundary and the closest training observations.
These closest observations are called support vectors.

### 3. Hinge Loss
Hinge loss measures classification errors and violations of the margin.

\[
L=\max(0,1-y(w^Tx+b))
\]
Where \(y\) represents the actual class label (-1 or +1).

### 4. Objective Function
The model minimizes the following objective:
\[
J(w,b)=\lambda\|w\|^2+
\frac{1}{n}\sum_{i=1}^{n}
\max(0,1-y_i(w^Tx_i+b))
\]
The regularization term controls model complexity, while hinge loss encourages correct classification with an appropriate margin.

## Implementation
The Linear SVM was implemented using NumPy without using Scikit-learn's SVM implementation.
The implementation includes:
- Feature standardization.
- Weight and bias initialization.
- Hinge loss calculation.
- Gradient-based parameter updates.
- Regularization.
- Prediction using the decision function.
- Test-set accuracy evaluation.
- Decision boundary and margin visualization.

## Dataset
A small synthetic dataset was used.
The two input features are:
- Study hours.
- Attendance percentage.
The target variable contains two classes:
- Class -1: Fail.
- Class +1: Pass.
The dataset contains 10 training observations and 4 test observations.

## Model Configuration
| Parameter | Value |
|---|---:|
| Learning rate | 0.001 |
| Regularization parameter | 0.01 |
| Epochs | 5000 |

## Results
**Trained weights:**
`[1.72578731, 1.44458751]`

**Trained bias:**
`0.111`

**Training hinge loss:**
`0.1223148678`

**Actual labels:**
`[-1, -1, 1, 1]`

**Predicted labels:**
`[-1, -1, 1, 1]`

**Test accuracy: 100%**
All four test observations were classified correctly.

## Visualizations
The implementation generates three visualizations:
1. Training dataset showing the two classes.
2. SVM decision boundary with margin lines.
3. Predictions on the test dataset.

## Observations and Limitations
The model achieved 100% accuracy on the small test dataset.
The learned decision boundary successfully separated the two classes in this experiment.
However, the dataset is very small and synthetic. The result does not establish generalization performance on more complex real-world data.
This implementation uses a linear SVM trained with gradient-based updates. Nonlinear kernels and more advanced optimization methods are not included.

## Tools and Technologies
- Python
- NumPy
- Matplotlib

## Learning Objective

The objective of this implementation was to understand the mathematical foundations of SVM, including decision boundaries, margins, support vectors, hinge loss, regularization, and gradient-based optimization.
