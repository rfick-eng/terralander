"""Drehbare 3D-Ansicht eines Höhenmodells als eigenständige HTML-Datei (ohne Internet)."""
import html
import json
from pathlib import Path

import numpy as np

import rechteck

TEMPLATE = Path(__file__).with_name("ansicht3d.html")


NARROW = 0.08   # m, gezeichnete Kantenlänge schmaler Objekte (ihre Breite ist nicht messbar)


def boxes(points, objects):
    """Jedes Objekt als einfacher Quader: Mitte x, y, Winkel, Länge, Breite, Höhe, schmal."""
    data = np.array([(p.x, p.y, p.h) for p in points], float).reshape(-1, 3)
    data = data[np.isfinite(data).all(1)]
    out = []
    for o in objects:
        box = (o.x, o.y, 0.0, o.laenge, o.breite)
        if o.schmal:
            box = (o.x, o.y, 0.0, NARROW, NARROW)
        else:
            try:
                r = rechteck.fit(data, o.x, o.y, o.hoehe)
                if r.fehler <= 0.03:
                    box = (r.x, r.y, r.winkel, 2 * r.a, 2 * r.b)
            except (ValueError, IndexError):
                pass        # zu wenig Messpunkte: achsparallele Maße aus der Karte
        out.append([round(float(v), 3) for v in (*box, o.hoehe, o.schmal)])
    return out


def save_view(file, hmap, spot, points, title, objects=()):
    """`points`: Messpunkte mit t, x, y, z (Flughöhe) und h (Geländehöhe)."""
    data = {
        "xs": np.round(hmap.xs, 3).tolist(),
        "ys": np.round(hmap.ys, 3).tolist(),
        "h": [[round(float(v), 4) if np.isfinite(v) else None for v in row] for row in hmap.h],
        "p": [[round(float(v), 3) for v in (p.t, p.x, p.y, p.z, max(p.h, 0.0))]
              for p in points[::5] if np.isfinite([p.t, p.x, p.y, p.z, p.h]).all()],
        "o": [[round(float(v), 3) for v in o] for o in objects],
        "b": boxes(points, objects),
        "spot": [round(float(v), 3) for v in spot[:3]] if spot else None,
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("__TITLE__", html.escape(title))
    page = page.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    Path(file).write_text(page, encoding="utf-8")
