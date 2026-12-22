# K-Nearest Neighbors (KNN)

## Overview

K-Nearest Neighbors (KNN) is a supervised machine learning algorithm used for classification and regression.
This implementation focuses on classification and uses NumPy to implement the algorithm from scratch without relying on Scikit-learn for model training or prediction.
KNN classifies a new data point by examining its K nearest training examples and assigning the majority class among those neighbours.

## Mathematical Foundations

### 1. Euclidean Distance
KNN uses a distance metric to measure how close two data points are.
This implementation uses Euclidean distance.
For two-dimensional points:
\[
d(A,B)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

For multiple dimensions:
\[
d(x,z)=\sqrt{\sum_{j=1}^{n}(x_j-z_j)^2}
\]
Where:
- \(x\) represents the new data point.
- \(z\) represents an existing training point.
- \(n\) represents the number of features.
A smaller distance indicates that two points are closer in the feature space.

### 2. Majority Voting
After calculating distances, the algorithm:
1. Sorts training points by distance.
2. Selects the K nearest neighbours.
3. Extracts their class labels.
4. Counts the occurrences of each class.
5. Assigns the most frequent class to the new point.

The predicted class is the class with the highest frequency among the selected neighbours.

## Implementation
The implementation includes:

- A manually constructed classification dataset.
- Euclidean distance calculation using NumPy.
- Distance sorting.
- Selection of K nearest neighbours.
- Majority voting.
- Classification predictions.
- Accuracy evaluation.
- Experiments with different K values.
- Data visualization using Matplotlib.

## Dataset
The implementation uses a small, manually constructed two-dimensional dataset containing two classes:

- Class 0
- Class 1

The dataset is divided into training and testing sets.

Each observation contains two numerical features, allowing the classification process to be visualized in two-dimensional space.

## Experiment 1: Classification Performance
The classifier was evaluated using a separate test dataset.

### Results
- Actual labels: `[0, 0, 1, 1]`
- Predicted labels: `[0, 0, 1, 1]`
- Correct predictions: 4
- Total predictions: 4
- Accuracy: 100%

Accuracy is calculated as:

\[
Accuracy=\frac{\text{Correct Predictions}}{\text{Total Predictions}}\times100
\]

The model correctly classified all four test observations.
This result is specific to the small, artificially constructed dataset and does not establish performance on real-world data.

## Experiment 2: Effect of K
Different values of K were tested to observe how the number of neighbours affects classification.
The experiment used the following values:

\[
K\in\{1,3,5,7\}
\]

The new data point used for this experiment was:

`[2.8, 3.0]`

### Results
| K | Neighbour Labels | Prediction |
|---|---|---|
| 1 | [0] | 0 |
| 3 | [0, 0, 1] | 0 |
| 5 | [0, 0, 1, 0, 0] | 0 |
| 7 | [0, 0, 1, 0, 0, 0, 1] | 0 |

### Observations
The predicted class remained 0 for all tested values of K because Class 0 had the majority among the selected neighbours.
The experiment illustrates how K controls the number of neighbouring observations considered during classification.
A smaller K makes predictions more sensitive to individual nearby observations, while a larger K considers a broader neighbourhood.
The appropriate value of K depends on the dataset and should be selected using validation rather than assumed in advance.

## Model Evaluation
The classifier is evaluated using classification accuracy.

\[
Accuracy=\frac{\text{Correct Predictions}}{\text{Total Predictions}}
\]

Accuracy provides a basic measure of how many predictions match the actual class labels.

Further evaluation using validation data and additional classification metrics can provide a more reliable assessment of model performance.

## Key Learnings
Through this implementation, the following concepts were explored:
- Understanding distance-based classification.
- Implementing Euclidean distance mathematically.
- Calculating distances between data points.
- Sorting observations based on distance.
- Selecting the K nearest neighbours.
- Implementing majority voting.
- Understanding the influence of K on predictions.
- Evaluating classification accuracy.

## Limitations and Future Improvements

The current implementation has several limitations:
- The dataset is small and artificially constructed.
- Feature scaling has not yet been incorporated.
- The implementation uses a simple majority-voting approach.
- Model performance has not been evaluated using cross-validation.
- The experiments do not establish generalization to unseen real-world datasets.

Potential improvements include:
- Implementing feature scaling.
- Visualizing decision boundaries.
- Comparing different distance metrics.
- Selecting K using validation data.
- Comparing the implementation against Scikit-learn.
- Evaluating performance using additional classification metrics.

## Tools and Technologies
- Python
- NumPy
- Matplotlib

## Objective
To understand the mathematical foundations of K-Nearest Neighbors and develop an independent implementation of distance-based classification using Python and NumPy.
