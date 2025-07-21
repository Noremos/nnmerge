import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam

# Create synthetic dataset (similar to the image)
def generate_data():
    # Major class (blue) — cluster in the center
    major_x = np.random.uniform(160, 180, 50)
    major_y = np.random.uniform(20, 50, 50)
    major = np.column_stack((major_x, major_y))
    major_labels = np.zeros((50, 1))

    # Minor class (red) — upper and lower ring
    top_ring_x = np.linspace(145, 195, 10)
    top_ring_y = np.full_like(top_ring_x, 75)

    bottom_ring_x = np.linspace(145, 195, 10)
    bottom_ring_y = np.full_like(bottom_ring_x, 5)

    side_ring_x = np.array([145, 150, 195, 190])
    side_ring_y = np.array([45, 60, 60, 45])

    minor_x = np.concatenate([top_ring_x, bottom_ring_x, side_ring_x])
    minor_y = np.concatenate([top_ring_y, bottom_ring_y, side_ring_y])
    minor = np.column_stack((minor_x, minor_y))
    minor_labels = np.ones((len(minor), 1))

    # Combine
    X = np.vstack((major, minor))
    y = np.vstack((major_labels, minor_labels))

    return X, y

# Generate and split data
X, y = generate_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build neural network
model = Sequential([
    Dense(16, input_shape=(2,), activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification
])

model.compile(optimizer=Adam(0.01), loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
model.fit(X_train, y_train, epochs=50, batch_size=8, verbose=1, validation_data=(X_test, y_test))

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {acc:.2f}")


# Decision boundary
xx, yy = np.meshgrid(np.linspace(140, 200, 200), np.linspace(0, 80, 200))
grid = np.c_[xx.ravel(), yy.ravel()]
preds = model.predict(grid).reshape(xx.shape)

plt.contourf(xx, yy, preds, alpha=0.5, levels=[0, 0.5, 1], colors=['blue', 'red'])
plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap='bwr', edgecolor='k')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Decision Boundary')
plt.show()