# EPERIMENT 1
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load MNIST data (60000 train, 10000 test images of 28x28)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0   # normalize pixels to 0-1

# 2. Build ANN: Input -> Hidden layers -> Output
model = models.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),                        # 28x28 image -> 784 inputs
    layers.Dense(128, activation='relu'),    # hidden layer 1
    layers.Dense(64, activation='relu'),     # hidden layer 2
    layers.Dense(10, activation='softmax')   # output layer (digits 0-9)
])

# 3. Compile (backpropagation uses this loss + optimizer)
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train
model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# 5. Test accuracy
loss, acc = model.evaluate(x_test, y_test)
print("Test Accuracy:", acc)

# 6. Predict first 5 digits
pred = model.predict(x_test[:5]).argmax(axis=1)
print("Predicted:", pred)
print("Actual   :", y_test[:5])
