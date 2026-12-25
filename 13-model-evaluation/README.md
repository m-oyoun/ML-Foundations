# Model Evaluation from Scratch

## Overview
Classification metrics written in NumPy and used to evaluate a logistic regression model on real data.

## Metrics
- **Accuracy:** share of all predictions that are correct.
- **Precision:** of those flagged as cancer, how many really were.
- **Recall:** of the real cancer cases, how many were found.
- **F1:** balance of precision and recall.
- **ROC-AUC:** how well the model ranks cancer above non-cancer.

## Data
scikit-learn's breast cancer dataset (569 samples, 212 malignant), split 80/20. The model is scikit-learn's logistic regression; the metrics are mine and match scikit-learn's.

## Test results (threshold 0.5)
| | predicted benign | predicted malignant |
|---|---|---|
| actual benign | 71 | 1 |
| actual malignant | 3 | 39 |

Accuracy 96.5%, precision 97.5%, recall 92.9%, F1 95.1%, AUC 0.996.
5-fold cross-validated recall on training data: 94.7% (± 4.3).

## Effect of the threshold
| threshold | precision | recall |
|---|---|---|
| 0.2 | 91.1% | 97.6% |
| 0.5 | 97.5% | 92.9% |
| 0.8 | 100% | 85.7% |
A lower threshold catches more cancer cases but raises more false alarms. The right threshold should be chosen on validation data, not the test set.

![ROC](roc.png)

## Limitations
- One small dataset; not suitable for medical use.
