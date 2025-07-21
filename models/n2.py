import tensorflow as tf
from keras import layers, Layer
import keras
import models.nnc as nnc

complexity = 5
model = keras.Sequential([
    layers.Dense(128, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(20, activation='relu'),
    # layers.Dense(2, activation='relu'),
    layers.Dense(complexity, activation='sigmoid', name="Hidden"),
    layers.Dense(1, activation='sigmoid')  # Binary classification
	# layers.Dense(complexity, use_bias=True, activation=lambda x : tf.sign(x), name="Hidden"),
	# layers.Lambda(lambda x : tf.sigmoid(tf.reduce_sum(x, axis=1, keepdims=True) - (complexity - 0.5)), name="Output")

])

nnc.addOutput(model)

# model.compile(optimizer=keras.optimizers.Adam(0.01), loss='binary_crossentropy', metrics=['accuracy'])
model.compile(optimizer='adam',
              loss='mean_squared_error',
              metrics=['accuracy'])