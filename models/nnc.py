
import keras
from keras import layers
import tensorflow as tf


# Custom sign activation function: outputs -1 or +1
def sign_activation(x):
    return tf.sign(x)

# Custom threshold function for output layer
# def custom_output(x):
#     return tf.where(tf.reduce_sum(x, axis=1, keepdims=True) > 2.5, 1.0, 0.0)

def approx_output(x):
	return tf.sigmoid(tf.reduce_sum(x, axis=1, keepdims=True) - (complexity - 0.5))

def addOutput(model : keras.Sequential, number_of_inputs = 2, complexity=3):
	model.layers.append(layers.Dense(number_of_inputs, activation='relu'))

	#! my empl
	model.layers.append(layers.Dense(complexity, use_bias=True, activation=lambda x : tf.sign(x), name="Hidden"))
	model.layers.append(layers.Lambda(lambda x : tf.sigmoid(tf.reduce_sum(x, axis=1, keepdims=True) - (complexity - 0.5)), name="Output"))   # Output

	#! std
	# model.layers.append(layers.Dense(complexity, activation='relu', name="Hidden"))
	# model.layers.append(layers.Dense(1,  activation='sigmoid', name="Output"))   # Output
