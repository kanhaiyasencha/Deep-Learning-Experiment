# Iris Flower Classification Using Artificial Neural Network

## Project Overview
The objective of this experiment is to classify iris flowers into their respective species using an Artificial Neural Network. The model is implemented using TensorFlow and Keras with the Model Subclassing approach.

It predicts one of three flower species based on four numerical measurements.

## Dataset Description
The experiment uses the built-in Iris dataset provided by Scikit-learn.

The dataset contains 150 flower samples belonging to three species:

- Iris Setosa
- Iris Versicolor
- Iris Virginica

Each sample contains four input measurements:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The dataset is divided into:
- 80% Training Data
- 20% Testing Data

## Data Preprocessing
The following steps are performed before model training:

1. Load the Iris dataset.
2. Separate the input features and target labels.
3. Convert target labels into one-hot encoded format.
4. Split the dataset into training and testing sets.
5. Apply StandardScaler to normalize the input features.

## Model Development

This experiment uses the **Keras Model Subclassing API** to define a custom neural network class named `IrisModel`.

| Layer | Configuration |
|---|---|
| Input | 4 features |
| Hidden Layer 1 | 16 neurons, ReLU |
| Hidden Layer 2 | 8 neurons, ReLU |
| Output Layer | 3 neurons, Softmax |

The Softmax activation function assigns probabilities to the three flower categories.

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Model Type | Subclassing API |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | Accuracy |
| Epochs | 50 |

## Libraries Required

Install the required packages:

```bash id="h8v3wk"
pip install tensorflow numpy scikit-learn
```

## Execution Instructions

Save the program as `experiment4_iris_classification.py`.

Execute the following command:

```bash id="m1q5we"
python experiment4_iris_classification.py
```

The Iris dataset is included in Scikit-learn, so no separate dataset download is required.

## Model Evaluation
The trained model is evaluated using the test dataset.

The evaluation includes:
- Test loss
- Test accuracy
- Predicted species names for the first five test samples
- Actual species names for comparison

## Observation
The neural network learns to distinguish flower species using their physical measurements. The custom model class demonstrates how layers can be defined and connected through the Keras Subclassing API.

## Conclusion
This experiment demonstrates multiclass classification using an Artificial Neural Network. It provides practical experience with feature scaling, one-hot encoding, custom model creation, Softmax activation, and model evaluation using TensorFlow and Keras.
