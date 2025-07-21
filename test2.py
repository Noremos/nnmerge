import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD

# 1. Generate data
X, y = make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=0)

# Optional: add radial distance as feature
r = np.sqrt(X[:, 0]**2 + X[:, 1]**2)
X = np.column_stack((X, r))  # Now X has shape (500, 3)

# 2. Normalize
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Build model
model = Sequential([
    Dense(4, input_shape=(3,), activation='relu'),
    Dense(1, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer=SGD(learning_rate=0.03),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# 5. Train
model.fit(X_train, y_train, epochs=500, verbose=0)

# 6. Meshgrid for plotting
xx, yy = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-2, 2, 300))
rr = np.sqrt(xx**2 + yy**2)
grid = np.c_[xx.ravel(), yy.ravel(), rr.ravel()]
grid_scaled = scaler.transform(grid)
Z = model.predict(grid_scaled).reshape(xx.shape)

# 7. Plot
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=['#FFA07A', '#87CEFA'], alpha=0.8)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='coolwarm', edgecolors='k', s=30)
plt.title('Decision Boundary Formed by Neural Network')
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.grid(True)
plt.show()
