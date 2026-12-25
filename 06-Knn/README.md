# K-Nearest Neighbors from Scratch
A new point gets the most common class among its K closest training points, using NumPy.
$$d(x, z) = \sqrt{\sum_j (x_j - z_j)^2}$$

## Data
200 synthetic 2D points in two overlapping classes, split 80/20.

## Choosing K (validation data)
| K | accuracy |
|---|---|
| 1 | 97.5% |
| 3, 5, 7, 15 | 100% |
K = 3 was chosen as the smallest of the best values.

## Test accuracy (K = 3)
| model | accuracy |
|---|---|
| Mine | 92.5% |
| scikit-learn | 92.5% |

![Data](data.png)

## Limitations
- Slow on large data, since it checks every training point.
- Features on very different scales need scaling first.
- The validation set is small (40 points).
