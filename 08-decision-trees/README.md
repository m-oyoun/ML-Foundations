# Decision Tree Classifier from Scratch
## Overview
Predicts pass or fail from study hours and attendance by asking yes/no questions, built with NumPy.

## How it works
$$Gini = 1 - \sum p_i^2$$
Gini measures how mixed a group is (0 means all one class).
1. Try many split points on every feature.
2. Keep the split with the lowest weighted Gini.
3. Repeat inside each group.
4. Stop when a group is pure or the maximum depth is reached.

## Data
200 synthetic students, split 80/20. Values are not clipped to real-world limits.

## Choosing the depth
| max depth | train accuracy | validation accuracy |
|---|---|---|
| 1 | 94.2% | 95.0% |
| 2 | 96.7% | 95.0% |
| 3 | 97.5% | 97.5% |
| 5 | 99.2% | 95.0% |
| 10 | 100% | 95.0% |
Depth 3 had the best validation accuracy. Deeper trees fit the training data better without doing better on validation, a sign of overfitting.

## Test results (depth 3)
| model | accuracy |
|---|---|
| Mine | 95% |
| scikit-learn | 95% |
![Decision boundary](boundary.png)

## Limitations
- Deep trees can overfit.
- Small changes in data can change the tree.
- Tested only on synthetic data.
