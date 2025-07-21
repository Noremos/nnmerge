import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD

# Build the model
model = Sequential([
    Dense(4, input_shape=(2,), activation='relu', name="Hidden"),  # First hidden layer with 4 neurons
    Dense(1, activation='relu'),                    # Second hidden layer with 1 neuron
    Dense(1, activation='sigmoid')                  # Output layer (binary classification)
])

# Compile the model
optimizer = SGD(learning_rate=0.03)
model.compile(optimizer=optimizer,
              loss='binary_crossentropy',
              metrics=['accuracy'])


# # 4. Build model
# model = Sequential([
#     Dense(4, input_shape=(2,), activation='relu', name="Hidden"),
#     Dense(1, activation='relu'),
#     Dense(1, activation='sigmoid')
# ])
# model.compile(optimizer=SGD(learning_rate=0.03),
#               loss='binary_crossentropy',
#               metrics=['accuracy'])
