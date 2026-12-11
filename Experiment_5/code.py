# EXPERMENT 5
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, optimizers

# 1. Load + scale data
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

# 2. Function that builds a model from given settings
def build(hidden, neurons, dropout, lr):
    m = models.Sequential([layers.Input(shape=(30,))])
    for _ in range(hidden):
        m.add(layers.Dense(neurons, activation='relu'))
        if dropout > 0:
            m.add(layers.Dropout(dropout))          # dropout reduces overfitting
    m.add(layers.Dense(1, activation='sigmoid'))
    m.compile(optimizer=optimizers.Adam(lr), loss='binary_crossentropy', metrics=['accuracy'])
    return m

# 3. Different configurations: (hidden layers, neurons, dropout, lr, batch, epochs)
configs = {
    "Small (1x2)":      (1, 2,   0.0, 0.01,  32, 30),   # likely underfit
    "Medium (2x16)":    (2, 16,  0.0, 0.01,  32, 30),
    "Large (4x128)":    (4, 128, 0.0, 0.01,  16, 60),   # likely overfit
    "Large + Dropout":  (4, 128, 0.5, 0.01,  16, 60),   # fixes overfit
    "Low LR (0.0001)":  (2, 16,  0.0, 0.0001, 32, 30),  # learns slowly
}

# 4. Train every config and plot curves
plt.figure(figsize=(12, 5))
for name, (h, n, d, lr, bs, ep) in configs.items():
    hist = build(h, n, d, lr).fit(X_train, y_train, epochs=ep, batch_size=bs,
                                  validation_data=(X_test, y_test), verbose=0)
    plt.subplot(1, 2, 1); plt.plot(hist.history['val_accuracy'], label=name)
    plt.subplot(1, 2, 2); plt.plot(hist.history['val_loss'], label=name)
    print(f"{name:18} Train Acc: {hist.history['accuracy'][-1]:.3f} | "
          f"Val Acc: {hist.history['val_accuracy'][-1]:.3f}")

plt.subplot(1, 2, 1); plt.title("Validation Accuracy"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1, 2, 2); plt.title("Validation Loss");     plt.xlabel("Epoch"); plt.legend()
plt.show()
