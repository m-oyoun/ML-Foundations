# Logistic Regression from Scratch
Predicts pass or fail from study hours, using NumPy and gradient descent.
$$z = wx + b, \quad p = \frac{1}{1+e^{-z}}$$
If p is at least 0.5, predict pass. The loss is binary cross-entropy.
## Data
200 synthetic students with noise, split 80/20. Features are standardized using training data.
## Test accuracy
| model | accuracy |
|---|---|
| Mine | 87.5% |
| scikit-learn | 87.5% |
![Fit](fit.png)
![Loss](loss.png)

## Limitations
- Draws only a straight decision boundary.
- Synthetic data, so it says nothing about real students.
