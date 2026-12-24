# Multiple Linear Regression from Scratch
Linear regression with more than one input, built in NumPy with gradient descent.
$$\hat{y} = w_1x_1 + w_2x_2 + w_3x_3 + b$$

## Data
200 synthetic houses (size, bedrooms, age) with random noise, split 80/20. This is practice data, not real prices.

## Feature scaling
Size is in the thousands while bedrooms are 1 to 5. Without scaling (lr = 0.01) training diverged to NaN. Standardizing with the training mean and standard deviation fixed it:
$$x_{scaled} = \frac{x - \mu}{\sigma}$$

## Test results
| model | MAE | MSE | R² |
|---|---|---|---|
| Mine | 17.22 | 458.75 | 0.961 |
| scikit-learn | 17.22 | 458.75 | 0.961 |
![Loss](loss.png)
![Actual vs predicted](fit.png)

## Limitations
- Assumes a roughly linear relationship.
- Sensitive to outliers.
- Strongly related inputs make individual weights unreliable.
