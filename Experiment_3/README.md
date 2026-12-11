# California Housing Price Prediction Using PyTorch

## Project Overview
This experiment develops an Artificial Neural Network using PyTorch to estimate house prices based on different housing-related features. The model learns relationships between input variables and house values through supervised learning.

Unlike classification tasks, this experiment uses regression because the output is a continuous numerical value representing the predicted house price.

## Dataset Information
The California Housing dataset is obtained using Scikit-learn.

It contains information about California housing districts, including:
- Median income
- House age
- Average number of rooms
- Average number of bedrooms
- Population
- Average occupancy
- Latitude
- Longitude

**Dataset characteristics:**
- Total samples: 20,640
- Input features: 8
- Training data: 80%
- Testing data: 20%

The target house value is represented in units of $100,000.

## Data Processing
Before training, the dataset undergoes the following operations:

1. Load the California Housing dataset.
2. Separate input features and target values.
3. Divide the data into training and testing sets.
4. Apply StandardScaler to normalize the input features.
5. Convert the processed data into PyTorch tensors.

## ANN Implementation

The neural network is constructed using PyTorch's `nn.Sequential` architecture.

| Layer | Configuration |
|---|---|
| Input Layer | 8 features |
| Hidden Layer 1 | 64 neurons, ReLU |
| Hidden Layer 2 | 32 neurons, ReLU |
| Output Layer | 1 neuron, Linear output |

The final layer uses no activation function because the model performs numerical prediction rather than classification.

## Training Setup

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.01 |
| Loss Function | Mean Squared Error (MSE) |
| Training Epochs | 200 |
| Batch Processing | Full training dataset |

The model updates its weights through backpropagation and gradient descent.

## Required Libraries

Install the following dependencies:

```bash
pip install torch numpy scikit-learn
```

## Program Execution

Save the source code as `experiment3_house_price.py`.

Run it using:

```bash
python experiment3_house_price.py
```

The California Housing dataset is downloaded automatically through Scikit-learn when required.

## Evaluation Methods

The model's prediction performance is measured using:

- **Mean Absolute Error (MAE):** Calculates the average absolute difference between predicted and actual values.
- **Root Mean Squared Error (RMSE):** Measures prediction errors while giving greater weight to larger errors.

Both metrics help evaluate the accuracy of the regression model.

## Expected Output
The program displays:
- Training loss at selected epochs.
- MAE score.
- RMSE score.
- Predicted house prices for the first five test samples.
- Actual house prices for comparison.

## Observation
The experiment illustrates how neural networks can learn from multiple numerical features to estimate housing prices. Feature scaling helps maintain consistent input ranges during training.

## Conclusion
This experiment demonstrates regression using an Artificial Neural Network implemented in PyTorch. It provides practical understanding of numerical data preprocessing, tensor operations, neural network training, backpropagation, and regression evaluation.
