# -*- coding: utf-8 -*-

import keras
import numpy as np
import os
#     # Visualize the decision boundary as lines
import matplotlib.pyplot as plt




### impl
import models.dataset as dataset
import models.n1 as nn


# x_train = dataset.x_train
# y_train = dataset.y_major_minor_train
# x_test = dataset.x_test
# y_test = dataset.y_test

import numpy as np
# Generate synthetic dataset
# X, y = make_circles(n_samples=500, noise=0.1, factor=0.5, random_state=0)

# # Split into train and test sets
# x_train, x_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.3, random_state=42
# )

import numpy as np
from sklearn.model_selection import train_test_split
import modopt


OMIT_LINES = True

def gen_inner_part(n_points, x_range, y_range):
    xs = []
    ys = []
    while len(xs) < n_points:
        x = np.random.uniform(x_range[0], x_range[1])
        y = np.random.uniform(y_range[0], y_range[1])

        xs.append(x)
        ys.append(y)

    return np.array(xs), np.array(ys)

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
    inner_width = width / 1.5
    inner_height = height / 4

    # Outer box (class 1) excludes inner + gap
    outer_margin_x = inner_width + gap_size
    outer_margin_y = inner_height + gap_size


    # Class 1: sample uniformly, reject if inside the gap
    start_x = center_x - outer_margin_x / 2
    start_y = center_y - outer_margin_y / 2

    parts_num = 3
    num_points = inner_width // parts_num

    origin_x = center_x - outer_margin_x / 2 + gap_size

    parts_range = []
    for i in range(parts_num):
        start_x = origin_x + (i) * (num_points)
        end_x = start_x + num_points - gap_size

        parts_range.append((start_x, end_x))


    t_points = n_points // 3
    n_points = t_points * 3

    y_range = (center_y - inner_height / 2 + gap_size / 2, center_y + inner_height / 2 - gap_size / 2)

    a = gen_inner_part(t_points, parts_range[0], y_range)
    b = gen_inner_part(t_points, parts_range[1], y_range)
    c = gen_inner_part(t_points, parts_range[2], y_range)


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


    def make_labels(a, b, c):

        shapre = t_points
        def make_label(mark : bool):
            return np.ones(shapre, dtype=int) if mark else np.zeros(shapre, dtype=int)

        return np.concatenate((make_label(a), make_label(b), make_label(c), labels1))

    # Combine the datasets
    X = np.vstack((np.column_stack(a), np.column_stack(b), np.column_stack(c), np.column_stack((x1, y1))))

    Y_a = make_labels(True, True, False)
    Y_b = make_labels(False, True, True)
    Y_c = make_labels(False, True, False)

    return (X,Y_a), (X, Y_b), (X, Y_c)


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class Triangle:
    def __init__(self, a : Point, b : Point, c : Point):
        self.a = a
        self.b = b
        self.c = c
        self.points = []

    def asNP(self):
        return np.array(self.points)

    # def area(self):
    #     """Calculates the area of a triangle given its vertices."""
    #     return abs((self.a.x * (self.b.y - self.c.y) + self.b.x * (self.c.y - self.a.y) + self.c.x * (self.a.y - self.b.y)) / 2.0)

    def inside(self, x, y):
        return self.insidep(Point(x,y))

    def insidep(self, p : Point):
        """
        Checks if a point (p_x, p_y) lies inside a triangle defined by
        vertices (a_x, a_y), (b_x, b_y), and (c_x, c_y).
        """
        def area(a : Point, b : Point, c : Point):
            """Calculates the area of a triangle given its vertices."""
            return abs((a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y)) / 2.0)

        # Calculate area of the main triangle ABC
        A = area(self.a,self.b,self.c)

        # Calculate areas of the three sub-triangles formed with point P
        A1 = area(p, self.b, self.c)  # PBC
        A2 = area(self.a, p, self.c)  # PAC
        A3 = area(self.a, self.b, p)  # PAB

        # Check if the sum of sub-triangle areas equals the main triangle area
        # Use a small epsilon for floating-point comparisons
        epsilon = 1e-9
        return abs(A - (A1 + A2 + A3)) < epsilon

    def insidep(self, p) -> bool:
        def sign(p1: Point, p2: Point, p3: Point) -> float:
            return (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)

        d1 = sign(p, self.a, self.b)
        d2 = sign(p, self.b, self.c)
        d3 = sign(p, self.c, self.a)

        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)

        return not (has_neg and has_pos)

    def xs(self):
        return np.array([self.a.x, self.b.x, self.c.x, self.a.x])

    def ys(self):
        return np.array([self.a.y, self.b.y, self.c.y, self.a.y])

class PRange():
    def __init__(self, size, l_coof : float, h_coof : float):
        self.l = int(size * l_coof)
        self.h = int(size * h_coof)

    def genRand(self):
        return np.random.uniform(self.l, self.h)

    def middle(self):
        return (self.h + self.l) / 2

class Rect():
    def __init__(self, ll : Point, hh : Point):
        self.ll = ll
        self.hh = hh
        pass

    def insidep(self, p : Point):
        return self.inside(p.x, p.y)

    def inside(self, x, y):
        return self.ll.x < x < self.hh.x and self.ll.y < y < self.hh.y

    def xs(self):
        return np.array([self.ll.x, self.ll.x, self.hh.x, self.hh.x])

    def ys(self):
        return np.array([self.ll.y, self.hh.y, self.hh.y, self.ll.y])


def create_triangle_dataset(n_points, width, height, gap_size):

    n_figures = 2

    n_points_in_figure = n_points // n_figures
    n_points =  n_points_in_figure * n_figures


    def genTriangle(x_l_coof, x_h_coof, y_l_coof, y_h_coof, points_count):
        nonlocal width
        nonlocal height

        range_x = PRange(width, x_l_coof, x_h_coof)
        range_y = PRange(height, y_l_coof, y_h_coof)
        triangle = Triangle(Point(range_x.l, range_y.l), Point(range_x.h, range_y.l), Point(range_x.middle(), range_y.h))

        while len(triangle.points) < points_count:
            p = Point(range_x.genRand(), range_y.genRand())
            if triangle.insidep(p):
                triangle.points.append((p.x,p.y))

        return triangle


    a_tra = genTriangle(0.2, 0.5, 0.7, 1, n_points_in_figure / 2)
    b_tra = genTriangle(0.3, 0.8, 0.1, 0.4, n_points_in_figure - n_points_in_figure / 2)
    b_tra_points_exclusive = []
    c_x_range = PRange(width, 0.4, 0.8)
    c_y_range = PRange(height, 0.2, 0.6)
    c_rect = Rect(Point(c_x_range.l, c_y_range.l), Point(c_x_range.h, c_y_range.h))
    c_rect_points_exclusive = []

    common_points = []
    for p in b_tra.points:
        if c_rect.inside(p[0], p[1]):
            common_points.append(p)
        else:
            b_tra_points_exclusive.append(p)

    b_tra_bigger = Triangle(b_tra.a, b_tra.b, b_tra.c)
    b_tra_bigger.a.x -= gap_size
    b_tra_bigger.b.x += gap_size
    b_tra_bigger.c.y += gap_size
    while len(c_rect_points_exclusive) < n_points_in_figure:
        p = (c_x_range.genRand(), c_y_range.genRand())
        if not b_tra_bigger.inside(p[0], p[1]):
            c_rect_points_exclusive.append(p)

    # Combine the datasets
    # A
    all_points = np.concatenate((a_tra.asNP(),
                            np.array(b_tra_points_exclusive),
                            np.array(common_points),
                            np.array(c_rect_points_exclusive)), axis=0)

    def make_label(shape, mark : bool):
        return np.ones(shape, dtype=int) if mark else np.zeros(shape, dtype=int)

    triangle_labels = np.concatenate((make_label(len(a_tra.points), True),
                                      make_label(len(b_tra_points_exclusive), True),
                                      make_label(len(common_points), True),
                                      make_label(len(c_rect_points_exclusive), False)))


    rect_labels =     np.concatenate((make_label(len(a_tra.points), False),
                                      make_label(len(b_tra_points_exclusive), False),
                                      make_label(len(common_points), True),
                                      make_label(len(c_rect_points_exclusive), True)))

    collision_labels =np.concatenate((make_label(len(a_tra.points), False),
                                      make_label(len(b_tra_points_exclusive), False),
                                      make_label(len(common_points), True),
                                      make_label(len(c_rect_points_exclusive), False)))


    # plt.scatter(np.array(c_rect_points_exclusive)[:, 0] / width, np.array(c_rect_points_exclusive)[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(a_tra.asNP()[:, 0] / width, a_tra.asNP()[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(b_tra.asNP()[:, 0] / width, b_tra.asNP()[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)

    # plt.xlabel('X1')
    # plt.ylabel('X2')
    # # plt.title('Training Data Points')
    # # plt.legend()
    # plt.savefig(f"figures/1a.svg", dpi=300)
    # plt.savefig(f"figures/1a.png", dpi=300)
    # plt.close()
    # # plt.show()

    # plt.scatter(np.array(c_rect_points_exclusive)[:, 0] / width, np.array(c_rect_points_exclusive)[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(a_tra.asNP()[:, 0] / width, a_tra.asNP()[:, 1] / height, s = 5, facecolors='blue')
    # plt.scatter(b_tra.asNP()[:, 0] / width, b_tra.asNP()[:, 1] / height, s = 5, facecolors='blue')
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)
    # plt.xlabel('X1')
    # plt.ylabel('X2')
    # plt.savefig(f"figures/1b.svg", dpi=300)
    # plt.savefig(f"figures/1b.png", dpi=300)
    # plt.close()

    # plt.scatter(a_tra.asNP()[:, 0] / width, a_tra.asNP()[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(np.array(b_tra_points_exclusive)[:, 0] / width, np.array(b_tra_points_exclusive)[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(np.array(c_rect_points_exclusive)[:, 0] / width, np.array(c_rect_points_exclusive)[:, 1] / height, s = 5, facecolors='red')
    # plt.scatter(np.array(common_points)[:, 0] / width, np.array(common_points)[:, 1] / height, s = 5, facecolors='red')
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)
    # plt.xlabel('X1')
    # plt.ylabel('X2')
    # plt.savefig(f"figures/1c.svg", dpi=300)
    # plt.savefig(f"figures/1c.png", dpi=300)
    # plt.close()

    # # # 3
    # plt.grid()
    # plt.fill(a_tra.xs() / width, a_tra.ys() / height, facecolor='lightgray', edgecolor='blue', linewidth=3)
    # plt.fill(b_tra.xs() / width, b_tra.ys() / height, facecolor='lightgray', edgecolor='blue', linewidth=3)
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)
    # plt.savefig(f"figures/3a.svg", dpi=300)
    # plt.close()

    # plt.grid()
    # plt.fill(c_rect.xs() / width, c_rect.ys() / height, facecolor='lightgray', edgecolor='red', linewidth=3)
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)
    # plt.savefig(f"figures/3b.svg", dpi=300)
    # plt.close()
    # # # plt.show()

    # plt.grid()
    # plt.scatter(a_tra.asNP()[:, 0] / width, a_tra.asNP()[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(np.array(b_tra_points_exclusive)[:, 0] / width, np.array(b_tra_points_exclusive)[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(np.array(c_rect_points_exclusive)[:, 0] / width, np.array(c_rect_points_exclusive)[:, 1] / height, s = 5, facecolors='none', edgecolors='grey')
    # plt.scatter(np.array(common_points)[:, 0] / width, np.array(common_points)[:, 1] / height, s = 5, facecolors='brown')
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)
    # plt.savefig(f"figures/4a.svg", dpi=300)
    # plt.close()

    # plt.grid()
    # plt.fill(a_tra.xs() / width, a_tra.ys() / height, facecolor='none', edgecolor='red', linewidth=2)
    # plt.fill(b_tra.xs() / width, b_tra.ys() / height, facecolor='none', edgecolor='red', linewidth=2)
    # plt.fill(c_rect.xs() / width, c_rect.ys() / height, facecolor='none', edgecolor='blue', linewidth=2)
    # plt.fill([0.4, 0.4, b_tra.c.x / width,0.78],[0.2, 0.3, b_tra.c.y / height, 0.2],  facecolor='lightgray', edgecolor='brown', linewidth=4)
    # plt.xlim(0, 1.0)
    # plt.ylim(0,1.1)
    # plt.savefig(f"figures/4b.svg", dpi=300)
    # plt.close()

    # exit(0)

    return (all_points, triangle_labels), (all_points, rect_labels), (all_points, collision_labels)

def draw_result(model, x_train, y_train, x_test, colors, names, name):
    # Extract weights and biases from the first (hidden) layer
    hidden_layer = model.get_layer('Hidden')
    weights, biases = hidden_layer.get_weights()

    mask = None
    if OMIT_LINES:
        if not x_test is None:
            mask = modopt.get_neurons_mask(weights, biases, x_test)
            weights, biases = modopt.mask_weights(weights, biases, mask)

    # print("Hidden layer weights:\n", weights)
    # print("Hidden layer biases:\n", biases)

    # Only works for Dense layers with 2D input and 1 output
    draw_normals = True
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
                line, = plt.plot(x_vals, y_vals, label=f'Neuron {i} boundary', linestyle='--')
                color = line.get_color()

                if not draw_normals:
                    continue

                idx_mid = len(x_vals) // 2
                x_mid = x_vals[idx_mid]
                y_mid = y_vals[idx_mid]
                
                norm_length = np.sqrt(w[0]**2 + w[1]**2)
                if norm_length > 0:
                    scale = 0.5
                    dx = w[0] / norm_length * scale
                    dy = w[1] / norm_length * scale
                    
                    plt.arrow(x_mid, y_mid, dx, dy, 
                            head_width=0.05, head_length=0.1, 
                            fc=color, ec=color, alpha=0.7)

    # Separate points by class for coloring
    x_major = x_train[y_train == 1]
    x_minor = x_train[y_train == 0]

    plt.scatter(x_major[:, 0], x_major[:, 1], color=colors[0], label=names[0], s=10)
    plt.scatter(x_minor[:, 0], x_minor[:, 1], color=colors[1], label=names[1], s=10)

    # # Color test points by their class in y_test
    # for cls, color, label in zip([1, 0], ['green', 'orange'], ['Test Major', 'Test Minor']):
    #     idx = (y_test == cls)
    #     plt.scatter(x_test[idx, 0], x_test[idx, 1], color=color, label=label, marker='x')
    # plt.grid()
    plt.xlim(mm- 0.5, mx+ 0.5)
    plt.ylim(mm - 0.5, mx + 0.5)

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Training Data Points')
    plt.legend()
    plt.savefig(f"fig/{name}.svg", dpi=300)
    plt.savefig(f"fig/{name}.png", dpi=300)
    plt.show()


def train_model(model, x_train : np.ndarray, y_train : np.ndarray, x_test, colors, names, name, again = True):

    global mm, mx
    ################
    maxv =  x_train.max()
    x_train = x_train.astype('float64') / maxv
    # x_test = x_test.astype('float64') / maxv

    mm = min(x_train.min(), mm)
    mx = max(x_train.max(), mx)

    indices = np.array(range(x_train.shape[0]))
    np.random.shuffle(indices)
    x_train = x_train[indices]
    y_train = y_train[indices]

    save_name = f'{name}.weights.h5'


    if os.path.exists(save_name) and not again:
        # model.build()
        keras.saving.load_weights(model, save_name)
        loss, accuracy = model.evaluate(x_train, y_train.copy(), verbose=1)
        print(accuracy)
        # return
    else:
        model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, verbose=1)

        # score = model.evaluate(x_test, y_test, verbose=0)
        # print("Test accuracy:", score)
        # print("Test accuracy:", score[1])

        model.save_weights(filepath=save_name, overwrite=True)


    draw_result(model, x_train, y_train, x_test, colors, names, name)


def combine_nns(model1 : keras.models.Model, model2 : keras.models.Model, x_test : np.ndarray):

    # Concatenate weights and biases separately
    w1s, b1s = model1.get_layer('Hidden').get_weights()
    w2s, b2s = model2.get_layer('Hidden').get_weights()

    mask1 = modopt.get_neurons_mask(w1s, b1s, x_test)
    mask2 = modopt.get_neurons_mask(w2s, b2s, x_test)

    def mask_weights_out_layer(weights, mask):
        new_weights = []
        new_biases = []
        for i in range(weights.shape[0]):
            if mask[i] == 1:
                new_weights.append(weights[i])

        return np.array(new_weights)

    if OMIT_LINES:
        w1, b1 = modopt.mask_weights(w1s, b1s, mask1)
        w2, b2 = modopt.mask_weights(w2s, b2s, mask2)
    else:
        w1, b1 = w1s, b1s
        w2, b2 = w2s, b2s

    combined_weights = np.concatenate([w1, w2], axis=1)
    combined_biases = np.concatenate([b1, b2], axis=0)

    hidden_size = combined_biases.shape[0]

    combined_model = nn.build_model(hidden_size)  # Create a new model with the same input shape as
    combined_model.get_layer('Hidden').set_weights((combined_weights, combined_biases))

    # Concatenate weights and biases separately
    w1s, b1 = model1.layers[1].get_weights()
    w2s, b2  = model2.layers[1].get_weights()

    if OMIT_LINES:
        w1 = mask_weights_out_layer(w1s, mask1)
        w2 = mask_weights_out_layer(w2s, mask2)
    else:
        w1 = w1s
        w2 = w2s

    combined_weights = np.concatenate([w1, w2], axis=0)
    combined_biases = (b1 + b2) * 2

    combined_model.layers[1].set_weights((combined_weights, combined_biases))


    return nn.compile_model(combined_model)


x_train = []
y_train = []


np.random.seed(42)
(x_train_a, y_train_a), (x_train_b, y_train_b), (x_train_c, y_train_c) = create_gap_dataset(1000, 10000, 10000, 700)
# (x_train_a, y_train_a), (x_train_b, y_train_b), (x_train_c, y_train_c) = create_triangle_dataset(1000, 10000, 10000, 700)

# x_test = np.array([(32,43),(1,54), (-45, 2), (33, 2), (10,43),
#                    (56,70), (43,86), (57, 51), (50,61), (56, 88)])

# y_test = np.array([0, 0, 0, 0, 0,
#                     1, 1, 1, 1, 1])

num_classes = 10
input_shape = (2, 1)


batch_size = 128
epochs = 300


save_name = 'w1.weights.h5'

mm = 1
mx = 0


model_a = nn.compile_model(nn.build_model(6))
model_b = nn.compile_model(nn.build_model(4))


def get_test_points(x, y):
    out_x = []
    out_y = []
    for i in range(0, y.shape[0], 5):
        out_x.append(x[i])
        out_y.append(y[i])

    return np.array(out_x), np.array(out_y)

# x_train_a, x_test_a, y_train_a, y_test_a = train_test_split(x_train_a, y_train_a, test_size=0.2, random_state=42)
# x_train_b, x_test_b, y_train_b, y_test_b = train_test_split(x_train_b, y_train_b, test_size=0.2, random_state=42)


x_test_a, y_test_a = get_test_points(x_train_a, y_train_a)
x_test_b, y_test_b = get_test_points(x_train_b, y_train_b)

x_test_a = x_test_a.astype('float64') / x_train_a.max()
x_test_b = x_test_b.astype('float64') / x_train_b.max()



train_model(model_a, x_train_a, y_train_a.copy(), x_test_a,  ['blue', 'red'], ['Triangles', 'noise'], "triangles", False)
train_model(model_b, x_train_b, y_train_b.copy(), x_test_b, ['green', 'orange'], ['Rectangle', 'noise'], "rectangle", False)

x_train_c = x_train_c.astype('float64') / x_train_c.max()
x_test_c, y_test_c = get_test_points(x_train_c, y_train_c)

merge_model = combine_nns(model_a, model_b, x_test_c)



# r = merge_model.fit(x_train_c, y_train_c.copy(), batch_size=batch_size, epochs=100)
# print(r)
loss, accuracy = merge_model.evaluate(x_train_c, y_train_c.copy(), verbose=1)
print(accuracy)
draw_result(merge_model, x_train_c, y_train_c, None, ['red', 'orange'], ['Main', 'noise'], "merged")


def plot_model_my(model, name):
    keras.utils.plot_model(
        model,
        to_file=f"{name}.png",
        show_shapes=True,
        show_dtype=True,
        show_layer_names=True,
        expand_nested=True,
        show_layer_activations=True,
        show_trainable=True,
        dpi=300)

    keras.utils.plot_model(
        model_a,
        to_file=f"{name}.svg",
        show_shapes=True,
        show_dtype=True,
        show_layer_names=True,
        expand_nested=True,
        show_layer_activations=True,
        show_trainable=True,
        dpi=300)


plot_model_my(model_a, 'model_triangles')
plot_model_my(model_b, 'model_rectangle')
new_model = nn.compile_model(nn.build_model(3))  # Create a new model with the same input shape as
plot_model_my(new_model, 'merge_model')
exit(0)

train_model(new_model, x_train_c, y_train_c.copy(), None, ['red', 'orange'], ['Main', 'noise'], "retrained", True)

# train_model(merge_model, x_train_c, y_train.copy(), ['red', 'orange'], ['Major 2', 'Minor 2'])
