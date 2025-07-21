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

def sign_activation(x):
    return tf.sigmoid(10 * x)  # steeper than regular sigmoid
    # return tf.clip_by_value((x + 1.) / 2., 0, 1)
    # return tf.sign(tf.sign(x) + 0.1)


# class HeavisideStepFunction(Layer):
#     def __init__(self, **kwargs):
#         super(HeavisideStepFunction, self).__init__(**kwargs)
    
#     def call(self, x):
#         return K.switch(K.greater(x, 0), K.ones_like(x), K.zeros_like(x))


# Build the model
model = keras.Sequential([
    layers.Input(shape=(2,), name="Input"),   # 2 input features
    layers.Dense(4, activation=sign_activation, name="Hidden"),  # Hidden layer with 3 neurons
    layers.Dense(1, activation='sigmoid'),  # Hidden layer with 3 neurons
])

# nnc.addOutput(model)

# Compile (loss is binary)
optimizer = SGD(learning_rate=0.03)
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])
