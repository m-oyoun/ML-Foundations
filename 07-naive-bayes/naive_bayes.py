import numpy as np
# Training dataset
# Features: Study hours, Attendance (%)
# Class 0 = Fail
# Class 1 = Pass
X_train = np.array([
    [1, 50],
    [2, 55],
    [2, 60],
    [3, 65],
    [3, 70],
    [4, 75],
    [5, 80],
    [6, 85],
    [7, 90],
    [8, 95]
], dtype=float)
y_train = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
# Gaussian probability density function
def gaussian_probability(x, mean, variance):

    exponent = np.exp(
        -((x - mean) ** 2) / (2 * variance)
    )

    return (1 / np.sqrt(2 * np.pi * variance)) * exponent
# Train Gaussian Naive Bayes
def train_naive_bayes(X, y):

    classes = np.unique(y)
    model = {}

    for cls in classes:

        X_class = X[y == cls]

        model[cls] = {
            "prior": len(X_class) / len(X),
            "mean": np.mean(X_class, axis=0),
            "variance": np.var(X_class, axis=0) + 1e-9
        }

    return model
# Predict a single observation
def predict_naive_bayes(model, x):

    probabilities = {}

    for cls, parameters in model.items():

        probability = parameters["prior"]

        for i in range(len(x)):

            probability *= gaussian_probability(
                x[i],
                parameters["mean"][i],
                parameters["variance"][i]
            )

        probabilities[cls] = probability

    return max(probabilities, key=probabilities.get)
# Train the model
model = train_naive_bayes(X_train, y_train)
# Testing dataset
X_test = np.array([
    [2, 55],
    [4, 72],
    [6, 85],
    [7, 90]
], dtype=float)
y_test = np.array([0, 0, 1, 1])
# Generate predictions
predictions = np.array([
    predict_naive_bayes(model, x)
    for x in X_test
])
# Calculate accuracy
accuracy = np.mean(predictions == y_test) * 100
# Display model parameters
print("MODEL PARAMETERS")
for cls, parameters in model.items():

    print(f"\nClass {cls}")

    print("Prior probability:", parameters["prior"])
    print("Mean:", parameters["mean"])
    print("Variance:", parameters["variance"])
# Display predictions
print("\nACTUAL LABELS:   ", y_test)
print("PREDICTED LABELS:", predictions)
print("\nAccuracy:", accuracy, "%")

