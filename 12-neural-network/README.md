# Neural Network from Scratch
## Overview
A network with one hidden layer that separates an inner circle from an outer ring, built with NumPy.

## How it works
1. **Forward pass:** 2 inputs go to hidden neurons (ReLU), then 1 output (sigmoid).
2. **Loss:** binary cross-entropy measures how wrong it is.
3. **Backpropagation:** work backwards to find each weight's share of the error.
4. **Gradient descent:** adjust the weights and repeat.

## Data
400 synthetic points in two slightly overlapping rings, split 80/20 and standardized using training data.

## Hidden neurons (validation data)
| neurons | train accuracy | validation accuracy |
|---|---|---|
| 1 | 62.9% | 63.8% |
| 2 | 62.1% | 57.5% |
| 4 | 91.7% | 83.8% |
| 8 | 90.8% | 87.5% |
| 32 | 91.3% | 87.5% |
1 or 2 neurons cannot wrap around a circle. 8 was chosen as the smallest of the best.

## Test results (8 neurons)
| model | accuracy |
|---|---|
| Mine | 92.5% |
| scikit-learn MLP | 93.75% |
The gap is one point out of 80. scikit-learn uses a different optimizer (Adam), so they are not identical.

![Loss](loss.png)
![Boundary](boundary.png)

## Limitations
- Only one hidden layer.
- Tested only on synthetic data.
