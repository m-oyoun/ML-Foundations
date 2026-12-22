# Neural Networks From Scratch Using NumPy
## Overview
This project implements a basic feedforward neural network from scratch using NumPy. The implementation demonstrates how a neural network learns to classify non-linear data through forward propagation, activation functions, loss calculation, backpropagation, and gradient descent.
The network contains one hidden layer and is trained on a synthetic two-dimensional classification dataset.

## Network Architecture
The neural network consists of:
- Input layer: 2 features
- Hidden layer: 8 neurons using ReLU activation
- Output layer: 1 neuron using sigmoid activation
The network performs binary classification, predicting one of two classes: 0 or 1.

## Mathematical Concepts
### 1. Forward Propagation
Forward propagation passes input data through the network to generate predictions.

Hidden layer:
Z₁ = XW₁ + b₁
A₁ = ReLU(Z₁)
Output layer:
Z₂ = A₁W₂ + b₂
A₂ = Sigmoid(Z₂)

### 2. Activation Functions
Two activation functions are implemented:

**ReLU**

ReLU(z) = max(0, z)
It introduces non-linearity into the hidden layer.

**Sigmoid**

Sigmoid(z) = 1 / (1 + e⁻ᶻ)
It converts the output into a probability between 0 and 1.

### 3. Loss Calculation
Binary cross-entropy measures the difference between actual labels and predicted probabilities.
Loss = -1/m Σ [y log(p) + (1-y) log(1-p)]
A lower loss indicates that the predictions are closer to the actual labels.

### 4. Backpropagation
Backpropagation calculates gradients of the loss with respect to the network's weights and biases using the chain rule of differentiation.
These gradients determine how each parameter contributes to the prediction error.

### 5. Gradient Descent
Gradient descent updates the weights and biases in the direction that reduces the loss.
Parameter update:
W = W - α × dW
b = b - α × db
Where α represents the learning rate.
## Dataset
A synthetic two-dimensional dataset was generated with two classes:
- Class 0: Points distributed closer to the centre.
- Class 1: Points distributed farther from the centre.
The dataset contains 100 observations and is divided into:
- Training samples: 80
- Testing samples: 20
The features are standardized using the training data's mean and standard deviation.

## Training Configuration
| Parameter | Value |
|---|---:|
| Hidden neurons | 8 |
| Learning rate | 0.03 |
| Epochs | 5,000 |
| Activation functions | ReLU, Sigmoid |
| Loss function | Binary Cross-Entropy |
| Optimizer | Gradient Descent |

## Experimental Results

### Training Loss
| Epoch | Loss |
|---:|---:|
| 0 | 1.115776 |
| 500 | 0.291899 |
| 1,000 | 0.159070 |
| 1,500 | 0.097840 |
| 2,000 | 0.066479 |
| 2,500 | 0.049247 |
| 3,000 | 0.038898 |
| 3,500 | 0.032017 |
| 4,000 | 0.027086 |
| 4,500 | 0.023387 |

The training loss decreased consistently throughout the training process, indicating that the network learned to reduce its prediction error.

### Test Performance
| Metric | Result |
|---|---:|
| Total test samples | 20 |
| Correct predictions | 20 |
| Incorrect predictions | 0 |
| Test accuracy | 100% |

All 20 test predictions matched their actual labels.

## Visualizations
The implementation generates three visualizations:
1. **Training Data:** Displays the two classes in the feature space.
2. **Training Loss:** Shows how the binary cross-entropy loss changes during training.
3. **Decision Boundary:** Displays the classification regions learned by the neural network alongside the test observations.

## Implementation Details
The neural network was implemented using NumPy without using pre-built neural network frameworks.
The implementation includes:
- Weight and bias initialization
- Forward propagation
- ReLU and sigmoid activation functions
- Binary cross-entropy loss
- Backpropagation
- Gradient descent
- Training and testing separation
- Prediction probabilities and classification
- Training loss and decision boundary visualizations

## Limitations
- The experiment uses a relatively small synthetic dataset.
- The network contains only one hidden layer.
- Only one learning rate and hidden-layer configuration were tested.
- The 100% test accuracy does not guarantee similar performance on real-world datasets.
- Further experiments are required to study generalization and the effects of different network architectures and hyperparameters.

## Conclusion
This implementation demonstrates the fundamental mathematical and computational processes behind a feedforward neural network.
By implementing forward propagation, activation functions, loss calculation, backpropagation, and gradient descent independently, the project provides an understanding of how a neural network learns from data without relying on a pre-built deep learning framework.
