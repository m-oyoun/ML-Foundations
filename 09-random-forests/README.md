# Random Forest

## Overview

This project implements a Random Forest classification algorithm from scratch using Python and NumPy.
A Random Forest combines multiple decision trees to make predictions. Instead of relying on a single tree, it trains several trees using randomly selected bootstrap samples and combines their predictions through majority voting.

## Mathematical Foundation

### 1. Gini Impurity
Gini impurity measures how mixed the classes are in a dataset.

\[
Gini = 1-\sum_{i=1}^{C}p_i^2
\]
Where:
- \(C\) is the number of classes.
- \(p_i\) is the proportion of samples belonging to class \(i\).
A lower Gini impurity indicates a purer group of samples.

### 2. Bootstrap Sampling
Each decision tree is trained using a randomly generated sample from the original training dataset.
Sampling is performed with replacement, meaning the same observation can appear more than once in a sample.

### 3. Random Feature Selection
At each split, a random subset of features is selected. The algorithm searches for the best split among those features using Gini impurity.
This introduces variation between individual trees.

### 4. Majority Voting
Every tree makes an independent prediction. The final prediction is the class receiving the most votes.

## Implementation
The algorithm was implemented using NumPy without using Scikit-learn's Random Forest implementation.
The implementation includes:
- Gini impurity calculation.
- Finding the best split.
- Recursive decision tree construction.
- Bootstrap sampling.
- Random feature selection.
- Training multiple decision trees.
- Majority voting for final predictions.
- Test-set evaluation.
- Decision boundary visualization.

## Dataset
A small synthetic dataset was used.
The two input features are:
- Study hours.
- Attendance percentage.
The target variable represents two classes:
- Class 0: Fail.
- Class 1: Pass.
The dataset contains 10 training observations and 4 test observations.

## Model Configuration
| Parameter | Value |
|---|---:|
| Number of trees | 10 |
| Maximum tree depth | 3 |
| Maximum features per split | 1 |
| Random state | 42 |

## Results
**Actual labels:**
`[0 0 1 1]`

**Predicted labels:**
`[0 1 1 1]`

**Accuracy: 75%**
Three out of four test observations were classified correctly.
All ten individual trees produced the same predictions:
`[0, 1, 1, 1]`
Consequently, majority voting produced the same predictions as the individual trees.

## Visualizations
The implementation generates three visualizations:
1. Training dataset showing the two classes.
2. Random Forest decision boundary.
3. Predictions on the test dataset.

## Observations and Limitations
The model achieved 75% accuracy on the test dataset.
Although the implementation trained ten decision trees, all trees produced identical predictions in this experiment. Therefore, majority voting did not change the final result.
This experiment uses a very small synthetic dataset, so its results are not sufficient to evaluate how well Random Forest performs on larger, more complex datasets.
A larger dataset and further experiments with model parameters would provide a more meaningful evaluation.

## Tools and Technologies
- Python
- NumPy
- Matplotlib

## Learning Objective
The objective of this implementation was to understand how Random Forest combines multiple decision trees, how bootstrap sampling and random feature selection introduce randomness, and how majority voting produces the final classification.
