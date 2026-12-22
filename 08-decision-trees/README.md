# Decision Tree Classifier From Scratch
## Overview
This project implements a Decision Tree Classifier from scratch using Python and NumPy.
The implementation uses Gini impurity as its splitting criterion to determine how observations should be divided into different classes.
It explores recursive tree construction, feature selection, decision boundaries, and classification predictions.

## Mathematical Foundation
A Decision Tree is a supervised machine learning algorithm used for classification and regression.
For classification, the algorithm recursively divides observations into smaller groups based on feature values.

### Gini Impurity
Gini impurity measures how mixed the class labels are within a group.

\[
Gini=1-\sum_{i=1}^{n}p_i^2
\]

Where:

- \(p_i\) represents the proportion of observations belonging to class \(i\).
- A Gini value of 0 indicates a completely pure group.

### Weighted Gini Impurity
When evaluating a potential split, the algorithm calculates the weighted impurity of the resulting groups.
\[
Gini_{split}=
\frac{N_L}{N}Gini_L+
\frac{N_R}{N}Gini_R
\]
Where:

- \(N_L\): Number of observations in the left group.
- \(N_R\): Number of observations in the right group.
- \(N\): Total number of observations.
The algorithm selects the split with the lowest weighted Gini impurity.

## Implementation
The Decision Tree Classifier was implemented independently using NumPy.
The implementation includes:
1. Calculating Gini impurity.
2. Evaluating possible feature splits.
3. Selecting the best feature and threshold.
4. Building the tree recursively.
5. Applying stopping conditions using maximum tree depth and pure nodes.
6. Predicting classes by traversing the tree.
7. Evaluating predictions using classification accuracy.

## Dataset
A small synthetic binary classification dataset was used.

Two numerical features were included:
- Study hours.
- Attendance percentage.

The target variable represents:
- Class 0: Fail.
- Class 1: Pass.
The dataset was divided into training and testing sets.

## Experimental Results

### Learned Tree Structure

The trained model produced the following structure:

```python
{
    'feature': 0,
    'threshold': 3.0,
    'left': 0,
    'right': 1
}
```
The model selected study hours as its splitting feature.
Its learned decision rule was:
- Study hours less than or equal to 3: Class 0.
- Study hours greater than 3: Class 1.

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
One observation was incorrectly classified.

## Visualizations
Three visualizations were generated:
1. **Training Dataset:** Displays the training observations according to their class labels.
2. **Decision Boundary:** Shows the regions assigned to each predicted class by the trained tree.
3. **Test Predictions:** Displays the predicted classes of the testing observations.

These visualizations help illustrate how the decision tree separates the feature space and classifies new observations.

## Key Concepts Explored
- Decision Tree Classification.
- Gini impurity.
- Weighted Gini impurity.
- Feature selection.
- Splitting thresholds.
- Recursive tree construction.
- Maximum tree depth.
- Decision boundaries.
- Classification accuracy.

## Current Limitations
- The implementation uses a small synthetic dataset.
- The tree uses Gini impurity as its only splitting criterion.
- The current implementation uses maximum depth as a stopping condition.
- More complex datasets and different tree depths have not yet been investigated.
- Performance on real-world datasets has not yet been evaluated.

## Future Improvements
- Test the implementation on real-world classification datasets.
- Investigate the effect of maximum tree depth.
- Compare Gini impurity with entropy and information gain.
- Visualize more complex decision boundaries.
- Compare results with Scikit-learn's DecisionTreeClassifier.
- Investigate overfitting and generalization.

## Tools and Technologies
- Python
- NumPy
- Matplotlib

## Objective

To understand the mathematical foundations of decision tree learning and independently implement a classification algorithm using recursive splitting and impurity-based feature selection.
