import tensorflow as tf
from keras import layers
import keras
import models.nnc as nnc
from keras.optimizers import SGD


# # Input layer: two inputs
# input_layer = Input(shape=(2,), name="Input")
# # Hidden layer: 3 neurons with sign activation
# hidden = Dense(3, use_bias=True, activation=sign_activation, name="Hidden")(input_layer)
# # Output layer: custom logic
# output = Lambda(custom_output, name="Output")(hidden)
# # Build model
# # model = Model(inputs=input_layer, outputs=output)

def sigmoid(x):
    return tf.sigmoid(x * 100)  # steeper than regular sigmoid
    # return tf.tanh(x * 100)  # steeper than regular sigmoid
    # return tf.clip_by_value((x + 1.) / 2., -1, 1)
    # return tf.sign(tf.sign(x) + 0.1)


# class HeavisideStepFunction(Layer):
#     def __init__(self, **kwargs):
#         super(HeavisideStepFunction, self).__init__(**kwargs)
    
#     def call(self, x):
#         return K.switch(K.greater(x, 0), K.ones_like(x), K.zeros_like(x))

def sign(x):
    # return tf.sigmoid(x * 100)  # steeper than regular sigmoid
    # return tf.tanh(x * 100)  # steeper than regular sigmoid
    # return tf.clip_by_value((x + 1.) / 2., -1, 1)
    return tf.sign(tf.sign(x) + 0.1)


def build_model(num, input_n = 2, use_sign = False):
    # Build the model

    if use_sign:
        model = keras.Sequential([
            layers.Input(shape=(input_n,), name="Input"),   # input input features
            layers.Dense(num, activation=sign, name="Hidden"),  # Hidden layer with 3 neurons
            layers.Dense(1, activation=tf.sign),  # Hidden layer with 3 neurons
        ])
    else:
        model = keras.Sequential([
            layers.Input(shape=(input_n,), name="Input"),   # input input features
            layers.Dense(num, activation=sigmoid, name="Hidden"),  # Hidden layer with 3 neurons
            layers.Dense(1, activation='sigmoid'),  # Hidden layer with 3 neurons
        ])

    return model

def compile_model(model):
    # Compile the model
    model.compile(optimizer=SGD(learning_rate=0.03),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model
model = compile_model(build_model(4))
