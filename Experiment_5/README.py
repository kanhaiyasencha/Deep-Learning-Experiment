# Breast Cancer Classification Using ANN

## Project Overview
This experiment investigates how different Artificial Neural Network architectures and training configurations affect classification performance. The Wisconsin Breast Cancer dataset is used to classify tumors into two categories: Benign and Malignant.

Multiple neural network configurations are trained and compared to understand the effects of network size, dropout regularization, and learning rate on model performance.

## Dataset Details
The experiment uses the built-in Breast Cancer dataset from Scikit-learn.

Dataset characteristics:
- Total samples: 569
- Input features: 30
- Output classes: 2
- Training data: 80%
- Testing data: 20%

The two classes are:
- Benign: Non-cancerous tumor.
- Malignant: Cancerous tumor.

## Data Preparation
The dataset is processed using the following steps:

1. Load the Breast Cancer dataset.
2. Separate input features and target labels.
3. Split the dataset into training and testing sets.
4. Apply StandardScaler to normalize the input features.

## Neural Network Configurations

A custom model-building function is used to create different ANN architectures.

Five configurations are evaluated:

| Configuration | Hidden Layers | Neurons | Dropout | Learning Rate |
|---|---:|---:|---:|---:|
| Small | 1 | 2 | 0.0 | 0.01 |
| Medium | 2 | 16 | 0.0 | 0.01 |
| Large | 4 | 128 | 0.0 | 0.01 |
| Large + Dropout | 4 | 128 | 0.5 | 0.01 |
| Low Learning Rate | 2 | 16 | 0.0 | 0.0001 |

All models use ReLU activation in their hidden layers and Sigmoid activation in the output layer.

## Training Parameters

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Evaluation Metric | Accuracy |
| Batch Size | 32 or 16 |
| Epochs | 30 or 60 |
| Validation Data | Testing dataset |

## Understanding the Techniques

- **Network Size:** Compares smaller and larger neural networks.
- **Dropout:** Randomly disables a proportion of neurons during training to help reduce overfitting.
- **Learning Rate:** Controls how quickly the model updates its weights.
- **Validation Accuracy:** Measures classification performance on the validation data.
- **Validation Loss:** Helps observe how well the model generalizes to unseen samples.

## Required Libraries

Install the dependencies using:

```bash
pip install tensorflow numpy scikit-learn matplotlib
```

## Execution

Save the code as `experiment5_breast_cancer.py`.

Run the program:

```bash
python experiment5_breast_cancer.py
```

## Results and Visualization
The program generates the following outputs:

1. Training accuracy for each ANN configuration.
2. Validation accuracy for each configuration.
3. Validation accuracy comparison graph.
4. Validation loss comparison graph.

The graphs help compare how different network architectures and training parameters influence model performance.

## Observation
Different ANN configurations produce different training and validation results. A small network may fail to learn complex patterns, while a larger network may become more prone to overfitting. Dropout is introduced to examine its effect on generalization, while a lower learning rate demonstrates slower model learning.

## Conclusion
This experiment demonstrates the impact of neural network architecture and hyperparameter selection on binary classification. By comparing five ANN configurations, it provides practical understanding of model complexity, dropout regularization, learning rates, overfitting, and performance visualization using TensorFlow and Keras.
