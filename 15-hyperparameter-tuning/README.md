# Hyperparameter Tuning

## Overview
This project demonstrates fundamental hyperparameter tuning techniques using a K-Nearest Neighbors (KNN) classifier implemented from scratch using NumPy.
The objective is to understand how different hyperparameter configurations are evaluated and how suitable parameters can be selected using cross-validation, Grid Search, and Random Search.
## Concepts Implemented

### 1. Hyperparameters
Hyperparameters are settings selected before or during model development that control how a machine learning algorithm operates.
In this implementation, the main hyperparameter is K, the number of nearest neighbors used by the KNN classifier.

### 2. Train/Test Split
The dataset is divided into:
- Training data: 80 observations (80%).
- Testing data: 20 observations (20%).
The training data is used for hyperparameter selection, while the testing data is reserved for final evaluation.

### 3. K-Fold Cross-Validation
Cross-validation evaluates a model configuration across multiple data splits.
The training dataset is divided into five folds. Each fold is used once for validation, while the remaining four folds are used for training.
The average accuracy across all five folds is used to evaluate each K value.

### 4. Grid Search
Grid Search systematically evaluates every specified hyperparameter configuration.
The implementation tests the following K values:
K = [1, 3, 5, 7, 9, 11, 13]
The configuration with the highest average cross-validation accuracy is selected.

### 5. Random Search
Random Search evaluates randomly selected hyperparameter configurations instead of testing every specified value.
The implementation randomly selects four K values from the available search space.
This demonstrates an alternative approach to hyperparameter selection.

### 6. Best Parameter Selection
The best configuration is selected based on average cross-validation accuracy.
The selected configuration is subsequently evaluated on the separate testing dataset.

## Dataset

A synthetic binary classification dataset is generated using NumPy.
- Total observations: 100
- Features: 2
- Classes: 0 and 1
- Training observations: 80
- Testing observations: 20
The two classes are generated around different centres, creating a relatively easy classification problem.
Features are standardized using the training dataset's mean and standard deviation.

## Training and Search Configuration
| Parameter | Value |
|---|---:|
| Algorithm | K-Nearest Neighbors |
| Training observations | 80 |
| Testing observations | 20 |
| Cross-validation folds | 5 |
| Grid Search configurations | 7 |
| Random Search configurations | 4 |
| Random state | 42 |

## Experimental Results
### Grid Search
| K | Mean Cross-Validation Accuracy |
|---:|---:|
| 1 | 100% |
| 3 | 98.75% |
| 5 | 100% |
| 7 | 100% |
| 9 | 100% |
| 11 | 100% |
| 13 | 100% |

Selected configuration:
- Best K: 1
- Best cross-validation accuracy: 100%
Several configurations achieved the same maximum accuracy. The implementation selects the first configuration with the highest score.

### Random Search
| K | Mean Cross-Validation Accuracy |
|---:|---:|
| 9 | 100% |
| 5 | 100% |
| 3 | 98.75% |
| 15 | 100% |

Selected configuration:
- Best K: 9
- Best cross-validation accuracy: 100%

### Final Test Performance
Grid Search was selected because its best score was equal to the Random Search score, and the implementation gives priority to Grid Search in a tie.
| Metric | Result |
|---|---:|
| Selected search method | Grid Search |
| Selected K | 1 |
| Test observations | 20 |
| Correct predictions | 20 |
| Incorrect predictions | 0 |
| Test accuracy | 100% |

## Visualizations
The implementation generates two visualizations:
1. **Grid Search Results:** Displays mean cross-validation accuracy for each tested K value.
2. **Random Search Results:** Displays the cross-validation accuracy of randomly selected K values.
These visualizations help compare hyperparameter configurations and understand the selection process.

## Implementation Details
The implementation includes:
- KNN classification from scratch.
- Euclidean distance calculation.
- Feature standardization.
- Training/testing separation.
- Five-fold cross-validation.
- Grid Search.
- Random Search.
- Best hyperparameter selection.
- Final test evaluation.
- Matplotlib visualizations.
No pre-built Scikit-learn tuning functions are used.

## Limitations
- The dataset is relatively small and easy to classify.
- Several K values achieved identical cross-validation accuracy.
- Only one hyperparameter, K, is tuned.
- Feature standardization is performed before cross-validation rather than independently within each fold, which can introduce data leakage.
- More challenging datasets and additional experiments are needed to compare the search methods meaningfully.

## Conclusion
This implementation demonstrates how hyperparameter tuning can improve the process of selecting machine learning model configurations.

By implementing cross-validation, Grid Search, and Random Search independently, the project provides an understanding of how different configurations are evaluated before final model testing.
