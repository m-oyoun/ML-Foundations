import numpy as np
import matplotlib.pyplot as plt
# Actual labels
y_actual = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
# Predicted probabilities
y_probabilities = np.array([
    0.10, 0.35, 0.60, 0.20, 0.80,
    0.45, 0.90, 0.70, 0.30, 0.15
])
# Convert probabilities into predicted labels
threshold = 0.5
y_predicted = (y_probabilities >= threshold).astype(int)
# Confusion matrix
TP = np.sum((y_actual == 1) & (y_predicted == 1))
TN = np.sum((y_actual == 0) & (y_predicted == 0))
FP = np.sum((y_actual == 0) & (y_predicted == 1))
FN = np.sum((y_actual == 1) & (y_predicted == 0))
confusion_matrix = np.array([
    [TN, FP],
    [FN, TP]
])
print("ACTUAL LABELS:")
print(y_actual)
print("\nPREDICTED LABELS:")
print(y_predicted)
print("\nCONFUSION MATRIX:")
print(confusion_matrix)
print("\nCONFUSION MATRIX DETAILS:")
print("True Negatives:", TN)
print("False Positives:", FP)
print("False Negatives:", FN)
print("True Positives:", TP)
# Accuracy
accuracy = (TP + TN) / len(y_actual)
# Precision
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
# Recall
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
# F1-score
f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0 else 0
)
print("\nEVALUATION METRICS:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1_score)
# ROC Curve
thresholds = np.linspace(0, 1, 101)
false_positive_rates = []
true_positive_rates = []
for threshold in thresholds:
    predictions = (y_probabilities >= threshold).astype(int)
    TP = np.sum((y_actual == 1) & (predictions == 1))
    TN = np.sum((y_actual == 0) & (predictions == 0))
    FP = np.sum((y_actual == 0) & (predictions == 1))
    FN = np.sum((y_actual == 1) & (predictions == 0))
    TPR = TP / (TP + FN) if (TP + FN) > 0 else 0
    FPR = FP / (FP + TN) if (FP + TN) > 0 else 0
    true_positive_rates.append(TPR)
    false_positive_rates.append(FPR)
false_positive_rates = np.array(false_positive_rates)
true_positive_rates = np.array(true_positive_rates)
# Sort points by false positive rate
order = np.argsort(false_positive_rates)
false_positive_rates = false_positive_rates[order]
true_positive_rates = true_positive_rates[order]
# Calculate AUC using trapezoidal integration
auc = np.trapezoid(
    true_positive_rates,
    false_positive_rates
)
print("\nROC-AUC SCORE:", auc)
# Visualizations
plt.figure(figsize=(12, 5))
# Confusion matrix visualization
plt.subplot(1, 2, 1)
plt.imshow(confusion_matrix, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Class 0", "Class 1"])
plt.yticks([0, 1], ["Class 0", "Class 1"])
for i in range(2):
    for j in range(2):
        plt.text(
            j, i,
            confusion_matrix[i, j],
            ha="center",
            va="center",
            color="black",
            fontsize=14
        )
# ROC curve visualization
plt.subplot(1, 2, 2)
plt.plot(
    false_positive_rates,
    true_positive_rates,
    label=f"ROC Curve (AUC = {auc:.3f})"
)
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
