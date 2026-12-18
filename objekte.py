"""Alle erhöhten Objekte in einem Höhenmodell finden und vermessen."""
from collections import namedtuple

import numpy as np
from scipy import ndimage

# Mitte, x- und y-Ausdehnung in m. schmal=2: unsicher, kann auch Messrauschen sein. schmal=1: kleiner als der Messfleck, dann ist die Höhe nur
# ein Mindestwert, weil der Sensor Oberseite und Boden daneben vermischt.
Objekt = namedtuple("Objekt", "x y laenge breite hoehe schmal", defaults=(0,))


def find_objects(hmap, min_height=0.04):
    """Vom höchsten zum niedrigsten Objekt.

    Der breite Messfleck erzeugt neben jedem Objekt Zwischenhöhen. Als Objekt zählen deshalb
    nur Zellen nahe der Oberkante, der Saum rundherum wird ihm zugeschlagen und verworfen.
    """
    rest = np.nan_to_num(hmap.h, nan=0.0).copy()
    around = np.ones((3, 3), bool)
    found = []
    bodies = []
    while rest.max() >= min_height:
        seed = np.unravel_index(rest.argmax(), rest.shape)
        labels, _ = ndimage.label(rest >= 0.75 * rest[seed], around)
        body = labels == labels[seed]
        top = float(np.percentile(rest[body], 75))
        i, j = np.nonzero(body)
        # Stufe direkt neben einem deutlich höheren Objekt: Messfleck auf dessen Kante.
        shadow = any(top < 0.6 * t and not (body & ~ndimage.binary_dilation(b, around, iterations=3)).any()
                     for b, t in bodies)
        if body.sum() >= 2 and not shadow:
            bodies.append((body, top))
            found.append(Objekt(float((hmap.xs[i.min()] + hmap.xs[i.max()]) / 2),
                                float((hmap.ys[j.min()] + hmap.ys[j.max()]) / 2),
                                float(np.ptp(i) + 1) * hmap.cell, float(np.ptp(j) + 1) * hmap.cell,
                                top))
        halo = ndimage.binary_dilation(body, around, iterations=2) & (rest < 0.75 * rest[seed])
        rest[body | halo] = 0.0
    return found


def find_narrow(points, known, threshold=0.010, window=0.45, margin=0.10):
    """Schmale Objekte direkt in den Messwerten entlang der Bahn suchen.

    Die Karte mittelt sie weg. Entlang der Bahn sind sie als kurzer Buckel zu sehen, der sich
    von der Umgebung (gleitendes Minimum und Maximum über `window`) abhebt.
    """
    data = np.array([(p.x, p.y, p.h) for p in points if np.isfinite(p.h)])
    if len(data) < 50:
        return []
    smooth = ndimage.uniform_filter1d(data, 9, axis=0)
    path = np.r_[0, np.cumsum(np.hypot(*np.diff(smooth[:, :2], axis=0).T))]
    s = np.arange(0, path[-1], 0.01)
    x, y, h = (np.interp(s, path, smooth[:, k]) for k in range(3))
    bump = h - ndimage.grey_opening(h, int(window / 0.01))
    labels, n = ndimage.label(bump > threshold)
    peaks = []
    for k in range(1, n + 1):
        i = np.flatnonzero(labels == k)
        if not 4 <= len(i) <= 40:
            continue
        w = bump[i]
        peak = (np.average(x[i], weights=w), np.average(y[i], weights=w), w.max())
        if not any(abs(peak[0] - o.x) < o.laenge / 2 + margin and
                   abs(peak[1] - o.y) < o.breite / 2 + margin for o in known):
            peaks.append(peak)
    found = []
    for px, py, ph in sorted(peaks, key=lambda p: -p[2]):      # Nachbarbahnen zusammenfassen
        for group in found:
            if np.hypot(px - group[0][0], py - group[0][1]) < 0.17:
                group.append((px, py, ph))
                break
        else:
            found.append([(px, py, ph)])
    out = []
    for group in map(np.array, found):
        cx, cy = np.average(group[:, :2], axis=0, weights=group[:, 2])
        out.append(Objekt(float(cx), float(cy), 0.0, 0.0, float(group[:, 2].max()),
                          1 if group[:, 2].max() >= 0.025
                          or (len(group) >= 2 and group[:, 2].max() >= 0.018) else 2))
    return out


def find_all(hmap, points):
    # Breit genug, oder zumindest groß und hoch: Ein Karton kann je nach Lage der Bahnen
    # schmaler wirken, sein Rand darf dann nicht als eigenes Objekt zählen.
    wide = [o for o in find_objects(hmap)
            if (min(o.laenge, o.breite) >= 0.20 and o.hoehe >= 0.045)
            or (o.laenge * o.breite >= 0.04 and o.hoehe >= 0.08)]
    # Außerhalb der Fläche wendet die Drohne, dort ist die Höhe unsicher.
    edge = 0.08
    def at_end(o):
        return not hmap.xs[0] + edge < o.x < hmap.xs[-1] - edge

    # Ganz schwache Spuren (unter 1,5 cm) zählen nur dort, wo die Höhe verlässlich ist.
    return wide + [o._replace(schmal=2) if o.hoehe < 0.05 and at_end(o) else o
                   for o in find_narrow(points, wide)
                   if not (o.hoehe < 0.015 and at_end(o))
                   and hmap.xs[0] - 0.03 <= o.x <= hmap.xs[-1] + 0.03
                   and hmap.ys[0] - 0.03 <= o.y <= hmap.ys[-1] + 0.03]


def table(objects):
    lines = ["Nr.  vor   links  Länge  Breite  Höhe   (cm)"]
    for n, o in enumerate(objects, 1):
        if o.schmal:
            lines.append(f"{n:2d}  {o.x * 100:4.0f}  {o.y * 100:5.0f}      schmal    "
                         f"mindestens {o.hoehe * 100:.0f}{'  (unsicher)' if o.schmal == 2 else ''}")
            continue
        lines.append(f"{n:2d}  {o.x * 100:4.0f}  {o.y * 100:5.0f}  {o.laenge * 100:5.0f}  "
                     f"{o.breite * 100:6.0f}  {o.hoehe * 100:4.1f}")
    return lines
