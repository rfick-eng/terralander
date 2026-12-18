"""Ein Rechteck an die Messwerte über einem Objekt anpassen: Mitte, Drehung und Größe."""
from collections import namedtuple

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

Rechteck = namedtuple("Rechteck", "x y winkel a b hoehe kante fehler")  # a, b: halbe Seiten


def _model(x, y, r):
    cx, cy, angle, a, b, height, blur = r
    c, s = np.cos(angle), np.sin(angle)
    u, v = (x - cx) * c + (y - cy) * s, (y - cy) * c - (x - cx) * s
    blur = abs(blur) + 0.005
    return height * expit((a - np.abs(u)) / blur) * expit((b - np.abs(v)) / blur)


def _thin(data, most=700):
    return data[::max(1, len(data) // most)]


def fit(data, x, y, height, size=None):
    """`data`: x, y, Geländehöhe. Startwert ist die Fläche um (x, y).

    `size`: bekannte Maße in m. Verhindert, dass eine falsch geschätzte Form die Mitte verschiebt.
    """
    a, b = (max(size) / 2, min(size) / 2) if size else (0.17, 0.13)
    low, high = ((a - .005, b - .005), (a + .02, b + .02)) if size else ((.06, .06), (.35, .35))
    data = _thin(data[np.hypot(data[:, 0] - x, data[:, 1] - y) < 0.36])
    best = None
    for angle in np.arange(0, np.pi, np.pi / 4):
        result = least_squares(lambda r: _model(data[:, 0], data[:, 1], r) - data[:, 2],
                               [x, y, angle, a, b, height, 0.02], loss="soft_l1", f_scale=0.02,
                               bounds=([x - .15, y - .15, -7, *low, .02, 0],
                                       [x + .15, y + .15, 7, *high, .4, .08]))
        if best is None or result.cost < best.cost:
            best = result
    error = float(np.mean(np.abs(_model(data[:, 0], data[:, 1], best.x) - data[:, 2])))
    return Rechteck(*map(float, best.x), error)


REACH = 0.25    # m, größte Verschiebung, die gesucht wird
PRIOR = 3.0     # Vorliebe für kleine Verschiebungen: senkt einzelne Ausreißer deutlich
WEAK = 0.5      # schwache Vorliebe, wenn die Messwerte klar für eine große sprechen
CLEAR = 0.80    # so viel kleiner muss der Restfehler dafür sein


def shift(rect, data):
    """Um wie viel ist dasselbe Rechteck in den frischen Messwerten verschoben?

    Im echten Flug wanderte die Position schon um 17 cm. Mit starker Vorliebe für kleine
    Verschiebungen wurden daraus 2 cm, und die Drohne landete neben dem Karton. Passt eine
    große Verschiebung deutlich besser zu den Messwerten, gilt deshalb sie.
    """
    careful, free = _shift(rect, data, PRIOR), _shift(rect, data, WEAK)
    return free if free[1] < CLEAR * careful[1] else careful


def _shift(rect, data, prior):
    data = _thin(data[np.hypot(data[:, 0] - rect.x, data[:, 1] - rect.y) < 0.45])
    shape = np.array(rect[:7])

    def residual(q):
        moved = shape.copy()
        moved[:2] += q[:2]
        return _model(data[:, 0], data[:, 1], moved) + q[2] - data[:, 2]

    def cost(q):
        e = residual(q)
        soft = np.sign(e) * 0.02 * np.sqrt(2 * (np.sqrt(1 + (e / 0.02) ** 2) - 1))
        return np.r_[soft, prior * q[:2]]
    best = min((least_squares(cost, [dx, dy, 0],
                              bounds=([-REACH, -REACH, -.02], [REACH, REACH, .02]))
                for dx in (-.08, .08) for dy in (-.08, .08)), key=lambda r: r.cost)
    return best.x[:2], float(np.mean(np.abs(residual(best.x))))
