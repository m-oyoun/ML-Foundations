# Polynomial Regression from Scratch
Fits a curve by adding powers of x as new inputs, trained with gradient descent in NumPy.
$$\hat{y} = w_1x + w_2x^2 + b$$
The curve is non-linear in x, but the model is still linear in its weights.
## Data
100 synthetic points from y = x² + 2 with noise, split 80/20. Features are standardized using training data.

## Degree comparison
| degree | train R² | test R² |
|---|---|---|
| 1 (straight line) | 0.930 | 0.966 |
| 2 | 0.968 | 0.977 |
| 6 | 0.969 | 0.979 |
Degree 2 improves on a straight line. Degree 6 adds almost nothing, so the simpler degree 2 is preferred.

## Test results (degree 2)
| model | MAE | MSE | R² |
|---|---|---|---|
| Mine | 2.15 | 7.70 | 0.977 |
| scikit-learn | 2.15 | 7.70 | 0.977 |
![Fit](fit.png)
![Loss](loss.png)

## Limitations
- A very high degree can overfit, especially with little data.
- Predictions outside the training range can be badly wrong.
