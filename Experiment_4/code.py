# EXPERMENT 4
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Model, layers
from tensorflow.keras.utils import to_categorical

# 1. Load Iris data (4 features, 3 species)
iris = load_iris()
X, y = iris.data, iris.target

# 2. One-hot encoding: 0 -> [1,0,0], 1 -> [0,1,0], 2 -> [0,0,1]
y = to_categorical(y, 3)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

# 3. Custom model class (subclassing method)
class IrisModel(Model):
    def __init__(self):
        super().__init__()
        self.h1 = layers.Dense(16, activation='relu')
        self.h2 = layers.Dense(8, activation='relu')
        self.out = layers.Dense(3, activation='softmax')   # softmax for 3 classes
    def call(self, x):
        return self.out(self.h2(self.h1(x)))

model = IrisModel()
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, verbose=0)

# 4. Evaluate
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("Test Accuracy:", acc)

# 5. Predict species names
pred = model.predict(X_test[:5]).argmax(axis=1)
print("Predicted:", [iris.target_names[i] for i in pred])
print("Actual   :", [iris.target_names[i] for i in y_test[:5].argmax(axis=1)])
