# Hyperparameter Tuning from Scratch
## Overview
Choosing K for KNN with cross-validation, grid search and random search, written in NumPy.

## How it works
1. Split the training data into 5 folds.
2. Train on 4, check on the 5th, and rotate.
3. Average the 5 scores for each K.
4. Grid search tries every K. Random search tries a few random ones.
5. Test the chosen K once on unseen data.
Scaling is done inside each fold, so validation data does not leak into training.

## Data
300 synthetic points in two overlapping classes, split 80/20.

## Results
| search | K tried | best K | CV accuracy |
|---|---|---|---|
| Grid | 16 | 25 | 85.4% |
| Random | 4 | 23 | 85.0% |

Random search came close with a quarter of the tries.
| K | test accuracy |
|---|---|
| 1 | 73.3% |
| 25 (tuned) | 81.7% |
scikit-learn's GridSearchCV also picked K = 25, with the same CV and test scores.

![Tuning](tuning.png)

## Limitations
- Several K values score almost the same.
- Tuned only one hyperparameter, on synthetic data.
