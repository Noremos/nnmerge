# -*- coding: utf-8 -*-

import keras
import numpy as np
import os
#     # Visualize the decision boundary as lines
import matplotlib.pyplot as plt




### impl
import models.dataset as dataset
import models.n1 as nn


x_train = dataset.x_train
y_train = dataset.y_major_minor_train
x_test = dataset.x_test
y_test = dataset.y_test



from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
import numpy as np
# Generate synthetic dataset
# X, y = make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=0)

# # Split into train and test sets
# x_train, x_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.3, random_state=42
# )

import numpy as np

def create_gap_dataset(n_points, width, height, gap_size):
    """
    Create a dataset with two classes separated by a gap.

    Parameters:
        n_points (int): Number of points per class.
        width (int): Width of the rectangle.
        height (int): Height of the rectangle.
        gap_size (int): Size of the gap in pixels.

    Returns:
        X: (2 * n_points, 2) array of (x, y) points.
        y: (2 * n_points,) array of labels (0 or 1).
    """
    center_x = width / 2
    center_y = height / 2

    # Inner box size (class 0)
    inner_width = width / 4
    inner_height = height / 4

    # Outer box (class 1) excludes inner + gap
    outer_margin_x = inner_width + gap_size
    outer_margin_y = inner_height + gap_size

    # Class 0: points in the center box
    x0 = np.random.uniform(center_x - inner_width / 2, center_x + inner_width / 2, n_points)
    y0 = np.random.uniform(center_y - inner_height / 2, center_y + inner_height / 2, n_points)
    labels0 = np.zeros(n_points, dtype=int)

    # Class 1: sample uniformly, reject if inside the gap
    x1 = []
    y1 = []
    while len(x1) < n_points:
        x = np.random.uniform(0, width)
        y = np.random.uniform(0, height)
        if not (center_x - outer_margin_x / 2 <= x <= center_x + outer_margin_x / 2 and
                center_y - outer_margin_y / 2 <= y <= center_y + outer_margin_y / 2):
            x1.append(x)
            y1.append(y)
    x1 = np.array(x1)
    y1 = np.array(y1)
    labels1 = np.ones(n_points, dtype=int)

    # Combine the datasets
    X = np.vstack((np.column_stack((x0, y0)), np.column_stack((x1, y1))))
    y = np.concatenate((labels0, labels1))

    return X, y


x_train = []
y_train = []


x_train, y_train = create_gap_dataset(1000, 300, 300, 100)

# diff = 50
# x_range = (30,130)
# y_range = (50,150)

# for _ in range(10):
#     for i in range(170):
#         if i > 10 and i <= 30:
#             continue
    
#         if i > 130 and i <= 150:
#             continue

#         val = np.random.uniform(0, 200)
#         if val > 150 and val <= 170:
#             continue

#         if val > 30 and val <= 50:
#             continue

#         x_train.append([i, val])
#         y_train.append(1 if i > 30 and i <= 130 and val > 50 and val <= 150 else 0)

# x_train = np.array(x_train)
# y_train = np.array(y_train)

x_test = np.array([(32,43),(1,54), (-45, 2), (33, 2), (10,43),
                   (56,70), (43,86), (57, 51), (50,61), (56, 88)])

y_test = np.array([0, 0, 0, 0, 0,
                    1, 1, 1, 1, 1])


################
maxv =  x_train.max()
x_train = x_train.astype('float64') / maxv
x_test = x_test.astype('float64') / maxv


indices = np.array(range(x_train.shape[0]))
np.random.shuffle(indices)
x_train = x_train[indices]
y_train = y_train[indices]

mm = x_train.min()
mx = x_train.max()


num_classes = 10
input_shape = (2, 1)


model = nn.model
again = True

batch_size = 128
epochs = 500


save_name = 'w1.weights.h5'


if os.path.exists(save_name) and not again:
    # model.build()
    keras.saving.load_weights(model, save_name)
else:
    model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)

    # score = model.evaluate(x_test, y_test, verbose=0)
    # print("Test accuracy:", score)
    # print("Test accuracy:", score[1])

    model.save_weights(filepath=save_name, overwrite=True)


# Extract weights and biases from the first (hidden) layer
hidden_layer = model.get_layer('Hidden')
weights, biases = hidden_layer.get_weights()
print("Hidden layer weights:\n", weights)
print("Hidden layer biases:\n", biases)

# Only works for Dense layers with 2D input and 1 output
if isinstance(hidden_layer, keras.layers.Dense) and weights.shape[0] == 2:

    # x linspace
    x_vals = np.linspace(mm, mx, 30)
    for i in range(weights.shape[1]):
        w = weights[:, i]
        b = biases[i]
        # Line: w0*x0 + w1*x1 + b = 0  =>  x1 = -(w0*x0 + b)/w1
        if w[1] != 0:
            # y linspace
            y_vals = -(w[0] * x_vals + b) / w[1]
            plt.plot(x_vals, y_vals, label=f'Neuron {i} boundary', linestyle='--')

# x_vals = np.linspace(0, 1, 30)
# y_vals = model.predict(np.array([x_vals, np.zeros_like(x_vals)]).reshape(-1, 2))
# plt.plot(x_vals, y_vals, label=f'W {1} boundary', linestyle='--')



# Separate points by class for coloring
x_major = x_train[y_train == 1]
x_minor = x_train[y_train == 0]

plt.scatter(x_major[:, 0], x_major[:, 1], color='blue', label='Major')
plt.scatter(x_minor[:, 0], x_minor[:, 1], color='red', label='Minor')

# Color test points by their class in y_test
for cls, color, label in zip([1, 0], ['green', 'orange'], ['Test Major', 'Test Minor']):
    idx = (y_test == cls)
    plt.scatter(x_test[idx, 0], x_test[idx, 1], color=color, label=label, marker='x')


plt.grid()
plt.xlim(mm- 0.5, mx+ 0.5)
plt.ylim(mm - 0.5, mx + 0.5)

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Training Data Points')
plt.legend()
plt.show()