# Linear Regression from Scratch
I built linear regression with NumPy to see how gradient descent works.

## The idea
Fit a straight line to the data:
$$\hat{y} = wx + b$$
Training keeps adjusting `w` and `b` to make the mean squared error smaller:
$$MSE = \frac{1}{n}\sum (y_i - \hat{y}_i)^2$$

## Files
- `model.py`: the algorithm
- `experiments.ipynb`: tests and graphs
## Learning rate (1000 epochs, data: y = 2x + 1)
| lr | w | b | MSE |
|---|---|---|---|
| 0.001 | 2.082 | 0.705 | 0.0159 |
| 0.01 | 2.004 | 0.986 | 0.000036 |
| 0.05 | 2.000 | 1.000 | 5e-17 |
| 0.1 | diverged | diverged | 3e+272 |
0.05 worked best. 0.001 was too slow and 0.1 blew up.
![Loss](loss.png)
## Epochs (lr = 0.01)
| epochs | w | b | MSE |
|---|---|---|---|
| 10 | 1.969 | 0.560 | 0.2865 |
| 100 | 2.082 | 0.705 | 0.0159 |
| 1000 | 2.004 | 0.986 | 0.000036 |
| 5000 | 2.000 | 1.000 | 6e-17 |
More epochs got closer to the true line.

## Test on noisy data (80/20 split)
| model | MAE | MSE | R² |
|---|---|---|---|
| Mine | 1.436 | 3.435 | 0.896 |
| scikit-learn | 1.436 | 3.435 | 0.896 |
My model matches scikit-learn.
![Fit](fit.png)
## What I learned
- `w` (slope) is the change in the prediction when x increases by 1. `b` (intercept) is the prediction when x = 0.
- Gradient descent starts with w = 0 and b = 0. In each epoch it computes the gradients of the MSE with respect to w and b, then moves both in the opposite direction, scaled by the learning rate.
- If the learning rate is too small, training converges slowly and may not get close within the chosen epochs. If it is too large, the updates overshoot the minimum and the loss can diverge.
## Limitations
- It assumes a roughly linear relationship, so it underfits curved data.
- It is sensitive to outliers, because squaring gives large errors much more weight.
- Predictions far outside the range of the training data can be unreliable.
