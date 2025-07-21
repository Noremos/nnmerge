import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# 1. Generate simple data
np.random.seed(0)
X = np.random.uniform(-1, 1, size=(1000, 1))  # x in [-1, 1]
y = (X[:, 0] >= 0).astype(int)  # Class 1 if x >= 0, else 0

# 2. Build a simple model
model = keras.Sequential([
    layers.Dense(1, input_shape=(1,), activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Train the model
model.fit(X, y, epochs=20, batch_size=32, verbose=1)

# 4. Plot results
x_test = np.linspace(-1.5, 1.5, 300).reshape(-1, 1)
y_pred = model.predict(x_test)

plt.scatter(X, y, alpha=0.2, label='Training data')
plt.plot(x_test, y_pred, color='red', label='Model prediction')
plt.axvline(0, color='green', linestyle='--', label='True decision boundary')
plt.xlabel("x")
plt.ylabel("Predicted probability")
plt.title("Simple 1D Classifier")
plt.legend()
plt.show()
