import numpy as np

# Return 0 or 1 based on the position of the point relative to the line defined by weights and bias
def detect_ordination(weights, b, p) -> int:
    # Line: w0*x0 + w1*x1 + b = 0  =>  x1 = -(w0*x0 + b)/w1
    # If p[1] > -(weights[0]*p[0] + b)/weights[1], return 1, else return 0
    if p[1] * weights[1] > -(weights[0]*p[0] + b):
        return 1
    else:
        return 0


def get_neurons_mask(weights : np.ndarray, biases : np.ndarray, test_points : np.ndarray):
    neurons_mask = np.zeros(biases.shape[0])

    layer_i = 0
    for b in biases:

        prev_dir = None
        for p in test_points:
            dir = detect_ordination(weights[:, layer_i], float(b), p)
            if prev_dir != None and prev_dir != dir:
                neurons_mask[layer_i] = 1
                break

            prev_dir = dir

        layer_i += 1


    return neurons_mask



def mask_weights(weights, biases, mask):
    new_weights = []
    new_biases = []
    for i in range(biases.shape[0]):
        if mask[i] == 1:
            new_weights.append(weights[:, i])
            new_biases.append(biases[i])

    return np.array(new_weights).T, np.array(new_biases)

def get_test_points(x, y):
    out_x = []
    out_y = []
    for i in range(0, y.shape[0], 5):
        out_x.append(x[i])
        out_y.append(y[i])

    return np.array(out_x), np.array(out_y)
