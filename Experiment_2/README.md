# SMS Spam Detection Using ANN

## Project Overview
This experiment focuses on building a neural network that automatically identifies whether an SMS message is legitimate (Ham) or unwanted (Spam). Text messages are converted into numerical representations using TF-IDF before being processed by the ANN model.

## Dataset Description
The experiment uses the SMS Spam Collection dataset, which contains two categories:

- **Ham:** Normal and legitimate text messages.
- **Spam:** Unwanted or promotional messages.

The dataset is loaded from an online TSV file using Pandas.

## Data Preparation
The following preprocessing operations are performed:

1. Convert text labels into numerical values (Ham = 0, Spam = 1).
2. Convert messages into lowercase.
3. Remove English stop words.
4. Apply TF-IDF vectorization to extract text features.
5. Limit the feature representation to 3000 features.
6. Divide the dataset into 80% training data and 20% testing data.

## Neural Network Structure

The model is implemented using the TensorFlow Functional API.

| Component | Configuration |
|---|---|
| Input | 3000 features |
| Dense Layer 1 | 64 neurons (ReLU) |
| Dense Layer 2 | 32 neurons (ReLU) |
| Output | 1 neuron (Sigmoid) |

The sigmoid activation function produces a probability used to determine whether a message is spam.

## Software Requirements
The experiment requires:
- Python
- TensorFlow
- Pandas
- Scikit-learn

Install the dependencies:

```bash
pip install tensorflow pandas scikit-learn
```

## Running the Program

Save the code as `experiment2_spam_detection.py` and execute:

```bash
python experiment2_spam_detection.py
```

An internet connection is required to retrieve the dataset.

## Training Parameters

| Parameter | Setting |
|---|---|
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Epochs | 5 |
| Batch Size | 32 |
| Validation Split | 10% |
| Classification Threshold | 0.5 |

## Performance Analysis
The model's predictions are evaluated using three classification metrics and a confusion matrix:

- **Accuracy:** Measures the proportion of correct predictions.
- **Precision:** Measures how many messages predicted as spam are actually spam.
- **Recall:** Measures how many actual spam messages are correctly identified.
- **Confusion Matrix:** Shows correct and incorrect classifications for both categories.

## Observation
TF-IDF converts text messages into numerical feature vectors, allowing the neural network to learn patterns associated with spam and legitimate messages.

## Conclusion
This experiment demonstrates the application of Artificial Neural Networks in text classification. It combines natural language preprocessing, TF-IDF feature extraction, and binary classification to distinguish spam messages from legitimate SMS messages.
