# Random Forest from Scratch
## Overview
Predicts pass or fail using many decision trees that vote, built with NumPy.

## How it works
1. For each tree, pick students at random, with repeats (bootstrap sampling).
2. At each split, let the tree look at one randomly chosen feature.
3. Pick the split with the lowest weighted Gini.
4. Every tree votes and the majority wins.

## Data
200 synthetic students, split 80/20. Values are not clipped to real-world limits.

## Number of trees (validation data)
| trees | accuracy |
|---|---|
| 1 | 90.0% |
| 5, 10, 50, 100 | 97.5% |
More than one tree helped. Beyond 5 there was no further gain here.

## Test results (50 trees, depth 3)
| model | accuracy |
|---|---|
| Mine | 95.0% |
| scikit-learn | 92.5% |
The gap is one student out of 40. The two use different randomness and combine tree votes differently, so it does not show mine is better. A single decision tree on the same data also scored 95%.

![Decision boundary](boundary.png)

## Limitations
- Slower and harder to read than one tree.
- Tested only on synthetic data.
