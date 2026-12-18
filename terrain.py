"""Geländehöhe aus Abstandssensor + Beschleunigung schätzen.

Das Flow-Deck misst nur den Abstand zum Untergrund, und der Kalman-Filter der
Crazyflie hält diesen Abstand für die absolute Höhe: Über einer Kiste steigt die
Drohne mit, stateEstimate.z bleibt fast gleich. Deshalb berechnen wir rückblickend
aus dem ganzen Flug die echte Höhe z über dem Startboden. Dann gilt
    Geländehöhe = z - Abstand.

Ausgleichsrechnung über alle Messungen:
  - z'' entspricht der gemessenen Beschleunigung (minus langsam driftendem Bias)
  - Geländehöhe ist meistens 0 (Boden), manchmal größer (Objekt), nie kleiner
Der Boden verankert z also immer wieder, dazwischen trägt die Beschleunigung.
Voraussetzung: ebener Boden, der zwischen den Objekten regelmäßig sichtbar ist.
"""
from collections import namedtuple

import numpy as np
from scipy import sparse
from scipy.linalg import solveh_banded
from scipy.spatial import cKDTree

# t [s], x/y/z_onboard [m], range [m] (nan = ungültig), az [m/s², ohne Schwerkraft]
Sample = namedtuple("Sample", "t x y z_onboard range az vbat tumbled")
Point = namedtuple("Point", "t x y range z h")

ACC_NOISE = 0.04     # m/s²/sqrt(Hz); an handtest/karton.csv angepasst, ohne Motorvibration
BIAS_DRIFT = 0.03    # m/s²/sqrt(s)
RANGE_STD = 0.20     # m; bewusst weich, sonst folgt z den Objekten statt der Beschleunigung

NEGATIVE = 25        # so viel stärker zählt Gelände unter dem Boden (unmöglich)
COUPLING_ROUNDS = 8


def estimate_terrain(samples, step=0.02):
    """Liste von Sample -> Liste von Point (auf `step` Sekunden ausgedünnt)."""
    raw = np.array([(s.t, s.x, s.y, s.range, s.az) for s in samples], float)
    raw = raw[np.isfinite(raw[:, 3])]
    if len(raw) < 10:
        return []
    bins = np.unique(np.floor((raw[:, 0] - raw[0, 0]) / step + 1e-6), return_index=True)[1]
    count = np.diff(np.append(bins, len(raw)))
    t, x, y, r, az = (np.add.reduceat(raw, bins, axis=0) / count[:, None]).T
    n, dt = len(t), np.diff(t)
    a = (az[:-1] + az[1:]) / 2

    # Unbekannte je Zeitpunkt: z, Geschwindigkeit, Bias -> Index 3k, 3k+1, 3k+2
    k = 3 * np.arange(n - 1)
    m = n - 1
    rows, cols, vals = [], [], []

    def put(row, col, val):
        rows.append(row), cols.append(col), vals.append(np.broadcast_to(val, (m,)))

    e1, e2, e3 = np.arange(m), np.arange(m) + m, np.arange(m) + 2 * m
    s1 = 1 / (ACC_NOISE * dt ** 1.5 / np.sqrt(12) + 1e-5)
    s2 = 1 / (ACC_NOISE * np.sqrt(dt))
    s3 = 1 / (BIAS_DRIFT * np.sqrt(dt))
    # z1 - z0 = dt * (v0 + v1) / 2
    put(e1, k + 3, s1), put(e1, k, -s1)
    put(e1, k + 1, -s1 * dt / 2), put(e1, k + 4, -s1 * dt / 2)
    # v1 - v0 = dt * (a - bias)
    put(e2, k + 4, s2), put(e2, k + 1, -s2), put(e2, k + 2, s2 * dt)
    # Bias driftet langsam
    put(e3, k + 5, s3), put(e3, k + 2, -s3)
    A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(3 * m, 3 * n))
    b = np.concatenate([np.zeros(m), s2 * dt * a, np.zeros(m)])
    N, rhs = (A.T @ A).tocsr(), A.T @ b
    band = np.zeros((6, 3 * n))
    for d in range(6):
        band[5 - d, d:] = N.diagonal(d)
    band[5, 2] += 1 / 0.3 ** 2          # Anfangs-Bias ungefähr 0
    band[5, 1] += 1 / 0.01 ** 2         # steht am Anfang
    band[5, 0] += 1 / 0.005 ** 2        # am Boden
    rhs[0] += r[0] / 0.005 ** 2

    def solve(w, ground=0.0):
        B, c = band.copy(), rhs.copy()
        B[5, ::3] += w
        c[::3] += w * (r + ground)
        return solveh_banded(B, c)[::3]

    # Erst konvex (schiefe L1-Norm = untere Hüllkurve), dann Objekte hart ausblenden.
    w0 = 1 / RANGE_STD ** 2
    z = solve(np.full(n, w0 * 1e-3))
    for _ in range(40):
        h = z - r
        z = solve(w0 * np.where(h > 0, 0.1, NEGATIVE) * 0.01 / np.maximum(np.abs(h), 0.005))
    for scale in (0.10, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02):
        h = z - r
        z = solve(w0 * np.where(h > 0, 1 / (1 + (h / scale) ** 2) ** 2, NEGATIVE))

    # Bahnen koppeln: Andere Überflüge derselben Stelle müssen dieselbe Höhe ergeben.
    near = cKDTree(np.column_stack([x, y])).query_ball_point(np.column_stack([x, y]), 0.10)
    others = [np.array([q for q in ids if abs(t[q] - t[p]) > 1.5], int)
              for p, ids in enumerate(near)]
    for _ in range(COUPLING_ROUNDS):
        h = z - r
        ground = np.array([np.median(h[q]) if len(q) >= 5 else 0.0 for q in others])
        ground[ground < 0.04] = 0.0         # Boden bleibt die feste Referenz
        e = h - ground
        w = np.where(h < 0, NEGATIVE, 1 / (1 + (e / 0.05) ** 2) ** 2)
        z = solve(w0 * w, np.where(h < 0, 0.0, ground))
    return [Point(*row) for row in np.column_stack([t, x, y, r, z, z - r]).tolist()]
