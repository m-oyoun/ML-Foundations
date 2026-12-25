# Gaussian Naive Bayes from Scratch
Predicts pass or fail from study hours and attendance, using NumPy.
$$P(C|x) \propto P(C)\prod_j P(x_j|C)$$
Each feature is modelled with a normal curve per class. Log probabilities are added to avoid very tiny numbers.

## Data
200 synthetic students, split 80/20. The generated values are not clipped to real-world limits.

## Test accuracy
| model | accuracy |
|---|---|
| Mine | 92.5% |
| scikit-learn | 92.5% |

![Data](data.png)

## Limitations
- Assumes features are independent within each class.
- Assumes each feature is roughly normally distributed.
