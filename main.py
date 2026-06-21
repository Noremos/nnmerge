# -*- coding: utf-8 -*-

import keras
import numpy as np
import os
#     # Visualize the decision boundary as lines
import matplotlib.pyplot as plt

import torch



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
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import modopt


DRAW_TEST = False

def print_metrics(model, x: np.ndarray, y: np.ndarray, name: str = "Data"):
    loss, accuracy = model.evaluate(x, y, verbose=0)
    y_pred_prob = model.predict(x, verbose=0)
    if y_pred_prob.ndim > 1 and y_pred_prob.shape[1] > 1:
        y_pred = np.argmax(y_pred_prob, axis=1)
    else:
        y_pred = (y_pred_prob.ravel() > 0.5).astype(int)

    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)

    print(f"{name}: loss={loss:.4f}, accuracy={accuracy:.4f}, precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}")
    return loss, accuracy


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

def combine_nns(model1 : keras.models.Model, model2 : keras.models.Model, x_test : np.ndarray, input_n=2, omit_lines=True):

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

    if omit_lines:
        w1, b1 = modopt.mask_weights(w1s, b1s, mask1)
        w2, b2 = modopt.mask_weights(w2s, b2s, mask2)
    else:
        w1, b1 = w1s, b1s
        w2, b2 = w2s, b2s

    combined_weights = np.concatenate([w1, w2], axis=1)
    combined_biases = np.concatenate([b1, b2], axis=0)

    hidden_size = combined_biases.shape[0]

    combined_model = nn.build_model(hidden_size, input_n=input_n)  # Create a new model with the same input shape as
    combined_model.get_layer('Hidden').set_weights((combined_weights, combined_biases))

    # Concatenate weights and biases separately
    w1s, b1 = model1.layers[1].get_weights()
    w2s, b2  = model2.layers[1].get_weights()

    if omit_lines:
        w1 = mask_weights_out_layer(w1s, mask1)
        w2 = mask_weights_out_layer(w2s, mask2)
    else:
        w1 = w1s
        w2 = w2s

    combined_weights = np.concatenate([w1, w2], axis=0)
    combined_biases = (b1 + b2) * 2

    combined_model.layers[1].set_weights((combined_weights, combined_biases))


    return nn.compile_model(combined_model)


def load_titanic_dataset():
    # load /Users/sam/Edu/papers/nnmerge/ds/Titanic-Dataset.csv
    # age and Pclass as features
    import pandas as pd
    df = pd.read_csv('/Users/sam/Edu/papers/nnmerge/ds/Titanic-Dataset.csv')
    df = df.dropna(subset=['Age', 'Pclass', 'Survived', 'Sex'])
    x_a = df[['Age', 'Fare']].values
    # normalize features (standard score)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    x_a = scaler.fit_transform(x_a)
    y_a = df['Survived'].values
    y_b = (df['Sex'] == 'female').astype(int).values
    y_c = ((df['Sex'] == 'female') & (df['Survived'] == 1)).astype(int).values
    return (x_a, y_a), (x_a, y_b), (x_a, y_c)

def load_earthquake_dataset():
    # load /Users/sam/Edu/papers/nnmerge/ds/Titanic-Dataset.csv
    # age and Pclass as features
    import pandas as pd
    df = pd.read_csv('/Users/sam/Edu/papers/nnmerge/ds/Earthquake.csv')
    df = df.dropna(subset=['Latitude', 'Longitude', 'Depth', 'Magnitude', 'Date'])
    x_a = df[['Latitude', 'Longitude']].values
    # normalize features (standard score)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    x_a = scaler.fit_transform(x_a)

    y_a = (df['Depth'].values > 50).astype(int)
    y_b = (df['Magnitude'] > 6).astype(int)
    y_c = ((df['Depth'] > 50) & (df['Magnitude'] > 6)).astype(int)
    return (x_a, y_a), (x_a, y_b), (x_a, y_c)


def load_activity_dataset():
    # load /Users/sam/Edu/papers/nnmerge/ds/Titanic-Dataset.csv
    # age and Pclass as features
    import pandas as pd
    df = pd.read_csv('/Users/sam/Edu/papers/nnmerge/ds/geophone-sensor-data.csv')
    df = df.dropna(subset=['mean', 'skewness', 'std_dev', 'energy', 'activity'])
    x_a = df[['std_dev', 'energy']].values
    # normalize features (standard score)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    x_a = scaler.fit_transform(x_a)

    y_a = (df['activity'].values == 'walking').astype(int)
    y_b = (df['activity'].values == 'running').astype(int)
    y_c = (df['activity'].values == 'waiting').astype(int)
    return (x_a, y_a), (x_a, y_b), (x_a, y_c)


def load_earthquake2_dataset():
    # load /Users/sam/Edu/papers/nnmerge/ds/Titanic-Dataset.csv
    # age and Pclass as features
    import pandas as pd
    df = pd.read_csv('ds/query.csv')
    df = df.dropna(subset=['latitude','longitude','depth','mag','magType','nst','gap','dmin','rms','net','type','horizontalError','depthError','magError','magNst'])
    # Привести magnitudes к единому знаменателю (приближённо к Mw) на основании magType
    def convert_to_mw(row):
        m = row['mag']
        t = str(row['magType']).strip().lower()
        # Простые аппроксимации переводов в Mw (приближённо)
        if t in ('mw', 'mww'):
            return m
        if t in ('ml', 'local'):
            return 0.67 * m + 0.76
        if t in ('mb', 'body'):
            return 0.85 * m + 0.2
        if t in ('ms', 'surface'):
            return 0.9 * m + 0.1
        # иначе оставить без изменений
        return m

    df['mag_mw'] = df.apply(convert_to_mw, axis=1)
    x_a = df[['depth', 'mag_mw']].values
    # normalize features (standard score)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    x_a = scaler.fit_transform(x_a)

    y_a = (df['rms'].values > 0.2).astype(int)
    y_b = (df['gap'].values < 200).astype(int)
    y_c = (df['rms'].values > 0.2) | (df['gap'].values < 200).astype(int)
    return (x_a, y_a), (x_a, y_b), (x_a, y_c)
# 1) Источник датасета - ANSS Comprehensive Earthquake Catalog (ComCat) через веб-интерфейс https://earthquake.usgs.gov/earthquakes/search/
# 2) Описание датасета - ComCat содержит унифицированный реестр землетрясений, зарегистрированных сетью сеизмологических станций США и международными партнёрами.
#    Каталог включает параметры события: дату и время, координаты эпицентра, глубину, магнитуду, тип магнитуды, качество измерения, а также дополнительные метрики точности и покрытия.
#    Эти данные используются для анализа сейсмической активности и оценки качества детекции.
# 3) Структура данных - в CSV-файле 22 колонки, среди которых latitude, longitude, depth, mag, magType, nst, gap, dmin, rms, net, type, horizontalError, depthError, magError, magNst.
# 4) Размер датасета в текущем варианте - примерно 1796 строк после очистки по ключевым столбцам.
# 5) Выбранные задачи:
#    a) y_a: классификация событий с высоким значением RMS (> 0.2) как индикатор плохой согласованности записи и низкого качества измерения;
#    b) y_b: классификация событий с большим азимутальным разрывом между станциями (gap < 200 считается приемлемым, поэтому для класса 1 взяты события с gap < 200);
#    c) y_c: объединённая задача И (AND), где событие положительное, если выполнено хотя бы одно из условий качества: RMS > 0.2 или gap < 200.
# 6) Выбранные признаки - глубина (depth) и магнитуда (mag). Обоснование: эти параметры определяют энергию и геометрическое расположение события,
#    при этом они напрямую связаны с качеством измерения и вероятностью наличия большого разрыва между станциями.
# 7) Обоснование параметров:
#    - depth: глубина влияет на распространение сейсмических волн и точность определения события;
#    - mag: магнитуда связана с силой землетрясения и может коррелировать с качеством записей, RMS и параметром gap;
#    - rms: метрика согласованности сигналов на станции, используется как индикатор надёжности измерения;
#    - gap: азимутальный разрыв между станциями, повышенный gap означает худшее покрытие и большую неопределённость.
# 8) Цель интеграции - построить модель, которая учитывает оба аспекта качества: точность измерения (RMS) и геометрическое покрытие станций (gap), чтобы выявлять события со сложными характеристиками.
# 9) Оценка точности моделей в эксперименте даёт около 0.97 на выбранном наборе данных, что демонстрирует высокую разделяющую способность выбранных признаков и бинарных целевых меток.


def random_sample(arr, size: int = 1) -> np.array:
    # index = np.random.choice(arr.shape[0], size, replace=False)
    return arr.sample(n=size, replace=False)

def laod_iris(sync: bool= False):
    import numpy as np
    import pandas as pd
    from sklearn import datasets
    from pandas import DataFrame
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from ctgan import CTGAN
    iris = datasets.load_iris()


    if sync:
        iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        iris_df['species'] = iris.target_names[iris.target]

        # Выбор данных для каждого типа ириса
        setosa = iris_df[iris_df['species'] == 'setosa']
        versicolor = iris_df[iris_df['species'] == 'versicolor']
        virginica = iris_df[iris_df['species'] == 'virginica']
        torch.manual_seed(77) # 47 57 77
        np.random.seed(77)
        #Создание модели нейросети
        ctgan = CTGAN(
            epochs=50, # Эпохи обучения, тут главное не переобучить нейросеть
        )
        ColSamples = 500
        nsize = 150
        # Обучение модели на основе данных о setosa. Не забудем что должны убрать последнюю
        #колонку, т.к. в ней содержится просто название цветка.
        ctgan.fit(setosa.iloc[:,:-1])
        # Генерация синтетических данных
        setosa = random_sample(ctgan.sample(ColSamples), nsize)
        # setosa['petal length (cm)'] -= 1

        # Генерация синтетических данных
        ctgan.fit(versicolor.iloc[:,:-1])
        versicolor = random_sample(ctgan.sample(ColSamples), nsize)
        # versicolor['petal length (cm)'] -= 1

        # Генерация синтетических данных
        ctgan.fit(virginica.iloc[:,:-1])
        virginica = random_sample(ctgan.sample(ColSamples), nsize)
        virginica['petal length (cm)'] += 1

        iris.data = np.concatenate((setosa, versicolor, virginica))

        ColSamples = nsize
    else:
        ColSamples = 50


    # Создание массива с ColSamples нулями
    zeros = np.zeros(ColSamples, dtype=int)

    # Создание массива с ColSamples единицами
    ones = np.ones(ColSamples, dtype=int)

    # Создание массива с ColSamples двойками
    twos = np.full(ColSamples, 2, dtype=int)

    # Объединение массивов в один
    new_data = np.concatenate((zeros, ones, twos))
    # Объединение существующего датасета с новыми данными
    iris.target = new_data
    # На всякий случай отсортируем
    iris.target = np.sort(iris.target)


    iris_frame = DataFrame(iris.data)
    # Делаем имена колонок такие же, как имена переменных:
    iris_frame.columns = iris.feature_names
    # Добавляем столбец с целевой переменной:
    iris_frame['target'] = iris.target
    # Для наглядности добавляем столбец с сортами:
    iris_frame['name'] = iris_frame.target.apply(lambda x: iris.target_names[x])
    # Смотрим, что получилось:
    print(iris_frame)

    data = iris_frame[['petal length (cm)', 'petal width (cm)']]
    ab_mask = iris_frame['target'].isin([0, 1])
    bc_mask = iris_frame['target'].isin([1, 2])
    a_mask = iris_frame['target'] == 0
    b_mask = iris_frame['target'] == 1
    c_mask = iris_frame['target'] == 2


    # test_data = iris_frame[['petal length (cm)', 'petal width (cm)']]
    # test_labels = iris_frame[['target']]

    # ab_data = iris_frame.loc[data, ['petal length (cm)', 'petal width (cm)']].to_numpy()
    # ab_labels = iris_frame.loc[ab_mask, ['target']].to_numpy().flatten()

    # bc_data = iris_frame.loc[data, ['petal length (cm)', 'petal width (cm)']].to_numpy()
    # bc_labels = iris_frame.loc[bc_mask, ['target']].to_numpy().flatten()

    # b_data = iris_frame.loc[data, ['petal length (cm)', 'petal width (cm)']].to_numpy()
    # b_labels = iris_frame.loc[b_mask, ['target']].to_numpy().flatten()

    data = data.to_numpy()
    ab_labels = ab_mask.to_numpy().astype(int)
    bc_labels = bc_mask.to_numpy().astype(int)
    b_labels  = b_mask.to_numpy().astype(int)


    return (data, ab_labels), (data, bc_labels), (data, b_labels)

class ClassType:
    name : str = None
    again : bool = False
    names : list = None
    epochs : int = 50
    mm : float = 1
    mx : float = 0
    batch_size : int = 32

    draw_result_plot : bool = True
    neuron_count : int = 5
    neuron_names : list = None
    neuron_colors : list = None

    x_desc = "X"
    y_desc = "Y"

    def train_model(self, model, x_train : np.ndarray, y_train : np.ndarray, x_test, colors, omit_lines):
        ################
        maxv =  x_train.max()
        x_train = x_train.astype('float64') / maxv
        # x_test2 = x_test.astype('float64') / maxv

        indices = np.array(range(x_train.shape[0]))
        np.random.shuffle(indices)
        x_train = x_train[indices]
        y_train = y_train[indices]

        save_name = f'ws/{self.name}.weights.h5'

        if os.path.exists(save_name) and not self.again:
            keras.saving.load_weights(model, save_name)
            print_metrics(model, x_train, y_train.copy(), name=f"{self.name} train")
        else:
            model.fit(x_train, y_train, batch_size=self.batch_size, epochs=self.epochs, verbose=1)
            model.save_weights(filepath=save_name, overwrite=True)
            print_metrics(model, x_train, y_train.copy(), name=f"{self.name} train")

        self.draw_result(model, x_train, y_train, x_test, colors, omit_lines)

    def draw_result(self, model, x_train, y_train, x_test, colors, omit_lines):
        if not self.draw_result_plot:
            return
        # Extract weights and biases from the first (hidden) layer
        hidden_layer = model.get_layer('Hidden')
        weights, biases = hidden_layer.get_weights()

        mask = None
        if omit_lines:
            if not x_test is None:
                mask = modopt.get_neurons_mask(weights, biases, x_test)
                weights, biases = modopt.mask_weights(weights, biases, mask)

        # print("Hidden layer weights:\n", weights)
        # print("Hidden layer biases:\n", biases)

        # Only works for Dense layers with 2D input and 1 output
        draw_normals = True
        if isinstance(hidden_layer, keras.layers.Dense) and weights.shape[0] == 2:

            # x linspace
            x_vals = np.linspace(self.mm, self.mx, 30)
            for i in range(weights.shape[1]):
                w = weights[:, i]
                b = biases[i]
                # Line: w0*x0 + w1*x1 + b = 0  =>  x1 = -(w0*x0 + b)/w1
                if w[1] != 0:
                    # y linspace
                    y_vals = -(w[0] * x_vals + b) / w[1]
                    name = self.neuron_names[i] if self.neuron_names and i < len(self.neuron_names) else str(i)
                    color = self.neuron_colors[i] if self.neuron_colors and i < len(self.neuron_colors) else None
                    line, = plt.plot(x_vals, y_vals, label=f'Границы нейрона {name}', linestyle='--', color = color)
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

        plt.scatter(x_major[:, 0], x_major[:, 1], color=colors[0], label=self.names[0], s=10)
        plt.scatter(x_minor[:, 0], x_minor[:, 1], color=colors[1], label=self.names[1], s=10)

        if DRAW_TEST and x_test is not None:
            plt.scatter(x_test[:, 0], x_test[:, 1], color='Black', marker='x', label='Test')

        # # Color test points by their class in y_test
        # for cls, color, label in zip([1, 0], ['green', 'orange'], ['Test Major', 'Test Minor']):
        #     idx = (y_test == cls)
        #     plt.scatter(x_test[idx, 0], x_test[idx, 1], color=color, label=label, marker='x')
        # plt.grid()
        mm = min(x_train.min(), self.mm)
        mx = max(x_train.max(), self.mx)
        plt.xlim(mm - 0.5, mx + 0.5)
        plt.ylim(mm - 0.5, mx + 0.5)

        plt.xlabel(self.x_desc)
        plt.ylabel(self.y_desc)
        plt.title('Визуализация границ нейронов и данных')
        plt.legend()
        plt.savefig(f"fig/{self.name}.svg", dpi=300)
        plt.savefig(f"fig/{self.name}.png", dpi=300)
        plt.show()


class NNMergeExperiment:
    a : ClassType = ClassType()
    b : ClassType = ClassType()
    merge : ClassType = ClassType()

    x_desc = "X"
    y_desc = "Y"

    omit_lines : bool = False

    def process(self, x_train_a, y_train_a, x_train_b, y_train_b, x_train_c, y_train_c, input_n=2):

        self.a.x_desc = self.x_desc
        self.a.y_desc = self.y_desc
        self.b.x_desc = self.x_desc
        self.b.y_desc = self.y_desc
        self.merge.x_desc = self.x_desc
        self.merge.y_desc = self.y_desc
        num_classes = 10
        input_shape = (2, 1)

        np.random.seed(0)
        torch.manual_seed(0)

        model_a = nn.compile_model(nn.build_model(self.a.neuron_count, input_n=input_n))
        model_b = nn.compile_model(nn.build_model(self.b.neuron_count, input_n=input_n))

        x_test_a, _ = modopt.get_test_points(x_train_a, y_train_a)
        x_test_b, _ = modopt.get_test_points(x_train_b, y_train_b)

        x_test_a = x_test_a.astype('float64') / x_train_a.max()
        x_test_b = x_test_b.astype('float64') / x_train_b.max()

        self.a.train_model(model_a, x_train_a, y_train_a.copy(), x_test_a,  ['blue', 'red'], self.omit_lines)
        self.b.train_model(model_b, x_train_b, y_train_b.copy(), x_test_b, ['green', 'orange'], self.omit_lines)

        x_train_c = x_train_c.astype('float64') / x_train_c.max()
        x_test_c, y_test_c = modopt.get_test_points(x_train_c, y_train_c)

        merge_model = combine_nns(model_a, model_b, x_test_c, input_n=input_n, omit_lines=self.omit_lines)

        # r = merge_model.fit(x_train_c, y_train_c.copy(), batch_size=batch_size, epochs=100)
        # print(r)
        print_metrics(merge_model, x_train_c, y_train_c.copy())
        self.merge.draw_result(merge_model, x_train_c, y_train_c, x_test_c, ['red', 'orange'], self.omit_lines)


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
        new_model = keras.Sequential([
            keras.layers.Input(shape=(input_n,), name="Input"),
            keras.layers.Dense(input_n * 4, activation='relu', name="Hidden"),
            keras.layers.Dense(1, activation='sigmoid', name="Output"),
        ])
        new_model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=['accuracy']
        )

        tertrainedClass = self.merge
        tertrainedClass.epochs = 300
        tertrainedClass.name = tertrainedClass.name + " retrained"
        tertrainedClass.neuron_colors = None
        tertrainedClass.neuron_names = None
        tertrainedClass.train_model(new_model, x_train_c, y_train_c.copy(), None, ['red', 'orange'], self.omit_lines)
        plot_model_my(new_model, 'retrain_model')
        #exit(0)



def test_iris():
    x_train = []
    y_train = []
    np.random.seed(42)
    # (x_train_a, y_train_a), (x_train_b, y_train_b), (x_train_c, y_train_c) = create_gap_dataset(1000, 10000, 10000, 700)
    # (x_train_a, y_train_a), (x_train_b, y_train_b), (x_train_c, y_train_c) = create_triangle_dataset(1000, 10000, 10000, 700)
    expr = NNMergeExperiment()

    colors = plt.get_cmap("tab10")

    expr.a.name = 'setosa и versicolor'
    expr.a.names = ['Ирис щетинистый и ирис разноцветный', 'ирис виргинский']
    expr.a.neuron_names = ["a0"]
    expr.a.neuron_colors = [colors(0)]
    expr.a.neuron_count = 5

    expr.b.name = 'versicolor и virginica'
    expr.b.names = ['Ирис щетинистый', 'Ирис разноцветный и ирис виргинский']
    expr.b.neuron_names = ["b0"]
    expr.b.neuron_colors = [colors(1)]
    expr.b.neuron_count = 1

    expr.merge.name = 'versicolor'
    expr.merge.names = ['Ирис разноцветный', 'Ирис щетинистый и ирис виргинский']
    expr.merge.neuron_names = ["a0", "b0"]
    expr.merge.neuron_colors = [colors(0), colors(1)]
    expr.merge.neuron_count = None

    expr.a.again = True
    expr.b.again = True
    expr.merge.again = True

    expr.omit_lines = True
    (x_train_a, y_train_a), (x_train_b, y_train_b), (x_train_c, y_train_c) = laod_iris()
    expr.process(x_train_a, y_train_a, x_train_b, y_train_b, x_train_c, y_train_c)
    # train_model(merge_model, x_train_c, y_train.copy(), ['red', 'orange'], ['Major 2', 'Minor 2'])


def test_iris_sync():
    expr = NNMergeExperiment()

    colors = plt.get_cmap("tab10")

    expr.a.name = 'sync setosa и versicolor'
    expr.a.names = ['Ирис щетинистый и ирис разноцветный', 'Ирис виргинский']
    expr.a.neuron_names = ["a0"]
    expr.a.neuron_colors = [colors(0)]
    expr.b.neuron_count = 5

    expr.b.name = 'sync versicolor и virginica'
    expr.b.names = ['Ирис щетинистый', 'Ирис разноцветный и Ирис виргинский']
    expr.b.neuron_names = ["b0"]
    expr.b.neuron_colors = [colors(1)]
    expr.b.neuron_count = 1

    expr.merge.name = 'sync versicolor'
    expr.merge.names = ['Ирис разноцветный', 'Ирис щетинистый и ирис виргинский']
    expr.merge.neuron_names = ["a0", "b0"]
    expr.merge.neuron_colors = [colors(0), colors(1)]

    expr.a.again = True
    expr.b.again = True
    expr.merge.again = True

    expr.x_desc = "длина лепестка (см)"
    expr.y_desc = "ширина лепестка (см)"

    expr.omit_lines = True
    (x_train_a, y_train_a), (x_train_b, y_train_b), (x_train_c, y_train_c) = laod_iris(True)
    expr.process(x_train_a, y_train_a, x_train_b, y_train_b, x_train_c, y_train_c)

def test_tornado_sync():
    import pandas as pd

    path1 = '/Users/sam/Edu/papers/nnmerge/ds/tornados.csv'
    path2 = 'ds/tornados.csv'
    if os.path.exists(path1):
        df = pd.read_csv(path1)
    elif os.path.exists(path2):
        df = pd.read_csv(path2)
    else:
        print('Tornado CSV not found, skipping test_tornado_sync')
        return

    # require columns: slat, slon, mag, inj
    if not all(c in df.columns for c in ['len', 'wid', 'f1', 'mag', 'st', 'sn', 'mo', 'dy', 'fc', 'f1', 'f2', 'f3', 'mag', 'inj']):
        print('Tornado CSV missing required columns (slat, slon, mag, inj)')
        return

    # Remove rows where fc is false / mag was not estimated
    if 'fc' in df.columns:
        fc_mask = pd.to_numeric(df['fc'], errors='coerce').fillna(0).astype(bool)
        df = df[fc_mask]
        if len(df) == 0:
            print('Tornado CSV has no rows with fc=True, skipping test_tornado_sync')
            return

    cols = ['len', 'wid', 'mag', 'st', 'sn', 'mo', 'dy', 'f1', 'f2', 'f3', 'f4']
    X = df[cols].copy()
    # Convert fc (Was the mag column estimated?) to integer (handle NaN/boolean)

    # Convert state postal abbreviation to integer codes
    state_codes, _ = pd.factorize(X['st'].fillna('').astype(str))
    X['st'] = state_codes
    X = X.to_numpy()

    # simple normalization
    X = X.astype('float64')
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    y_a = (df['fat'] > 0).astype(int).to_numpy()
    y_b = (df['inj'] > 0).astype(int).to_numpy()
    y_c = (y_a & y_b).astype(int)

    def balance_binary_classes(X_data, y_data, random_state=42):
        # return X_data, y_data
        idx_pos = np.where(y_data == 1)[0]
        idx_neg = np.where(y_data == 0)[0]
        if len(idx_pos) == 0 or len(idx_neg) == 0:
            return X_data, y_data
        n = min(len(idx_pos), len(idx_neg))
        rng = np.random.RandomState(random_state)
        sel_pos = rng.choice(idx_pos, n, replace=False)
        sel_neg = rng.choice(idx_neg, n, replace=False)
        sel = np.concatenate([sel_pos, sel_neg])
        rng.shuffle(sel)
        return X_data[sel], y_data[sel]

    X_a, y_a = balance_binary_classes(X, y_a, random_state=0)
    X_b, y_b = balance_binary_classes(X, y_b, random_state=1)
    X_c, y_c = balance_binary_classes(X, y_c, random_state=2)

    expr = NNMergeExperiment()
    colors = plt.get_cmap("tab10")

    expr.a.name = 'tornado fat others'
    expr.a.names = ['Fat', 'Not Fat']
    expr.a.draw_result_plot = False
    expr.a.neuron_count = 20

    expr.b.name = 'tornado injuries vs other'
    expr.b.names = ['Injuries', 'No injuries']
    expr.b.draw_result_plot = False
    expr.b.neuron_count = 50
    # tornado injuries vs none train: loss=0.4832, accuracy=0.8309, precision=0.8169, recall=0.8529, f1=0.8345

    expr.merge.name = 'tornado fat and injuries'
    expr.merge.names = ['Fat & Inj', 'Other']
    expr.merge.draw_result_plot = False
    expr.merge.neuron_count = 20

    expr.a.again = True
    expr.b.again = True
    expr.merge.again = True

    expr.process(X_a, y_a, X_b, y_b, X_c, y_c, len(cols))


import os
os.makedirs("ws", exist_ok=True)
os.makedirs("fig", exist_ok=True)

test_tornado_sync()
# test_iris_sync()
