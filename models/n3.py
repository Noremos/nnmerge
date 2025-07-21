
# class SimpleDense(Layer):
#     def __init__(self, units=32):
#         super().__init__()
#         self.units = units

#     # Create the state of the layer (weights)
#     def build(self, input_shape):
#         self.kernel = self.add_weight(
#             shape=(input_shape[-1], self.units),
#             initializer="glorot_uniform",
#             trainable=True,
#             name="kernel",
#         )
#         self.bias = self.add_weight(
#             shape=(self.units,),
#             initializer="zeros",
#             trainable=True,
#             name="bias",
#         )

#     # Defines the computation
#     def call(self, inputs):
#         return ops.matmul(inputs, self.kernel) + self.bias
