# MNIST Handwritten Digit Classification

## Project Overview
This experiment implements a feedforward Artificial Neural Network (ANN) to identify handwritten numerical digits. The model is trained on the MNIST dataset and learns to classify images into ten categories, from 0 to 9.

## Dataset Details
The MNIST dataset is provided by TensorFlow and consists of:
- Training samples: 60,000 images
- Testing samples: 10,000 images
- Image resolution: 28 × 28 pixels
- Number of output classes: 10

Each image is normalized by dividing its pixel values by 255, converting them into a range between 0 and 1.

## Network Design

The model follows a Sequential architecture:

1. Input layer accepting 28 × 28 images.
2. Flatten layer converting images into 784 input values.
3. First fully connected layer with 128 neurons and ReLU activation.
4. Second fully connected layer with 64 neurons and ReLU activation.
5. Final output layer with 10 neurons and Softmax activation.

## Tools and Libraries
- TensorFlow and Keras – Neural network implementation.
- Python – Programming language.
- MNIST – Handwritten digit dataset.

## Model Training
The network is compiled and trained using the following settings:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse Categorical Crossentropy |
| Metric | Accuracy |
| Epochs | 5 |
| Validation Data | 10% of training data |

## Execution

Install TensorFlow:

```bash
pip install tensorflow
```

Execute the experiment:

```bash
python experiment1_digit_recognition.py
```

TensorFlow automatically downloads the MNIST dataset when required.

## Expected Program Output
After execution, the program reports:
- Training and validation performance for each epoch.
- Evaluation loss and accuracy on test data.
- Predicted classes for the first five test images.
- Corresponding actual digit labels.

## Learning Outcome
The experiment demonstrates how an ANN processes image data, learns patterns through training, and predicts handwritten digits. It also provides practical experience with the TensorFlow Sequential API, activation functions, normalization, and model evaluation.

## Final Observation
A trained neural network can recognize handwritten digits by learning numerical patterns from image pixels. The comparison between predicted and actual labels helps examine the model's classification performance.
