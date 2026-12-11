# EXPERMENT 3
import torch, torch.nn as nn
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load data (price is in units of $100,000)
data = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42)

# 2. Scale features (important for ANN)
sc = StandardScaler()
X_train, X_test = sc.fit_transform(X_train), sc.transform(X_test)

# 3. Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

# 4. Model: output layer has NO activation (= linear) for regression
model = nn.Sequential(
    nn.Linear(8, 64), nn.ReLU(),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 1)
)
loss_fn = nn.MSELoss()                                    # mean squared error
opt = torch.optim.Adam(model.parameters(), lr=0.01)       # Adam optimizer

# 5. Training loop (forward -> loss -> backward -> update)
for epoch in range(200):
    pred = model(X_train)
    loss = loss_fn(pred, y_train)
    opt.zero_grad()
    loss.backward()      # backpropagation
    opt.step()           # update weights
    if epoch % 40 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# 6. Evaluate
with torch.no_grad():
    y_pred = model(X_test).numpy().flatten()

print("MAE :", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# 7. Predicted vs actual (first 5)
for p, a in zip(y_pred[:5], y_test[:5]):
    print(f"Predicted: ${p*100000:.0f}   Actual: ${a*100000:.0f}")
