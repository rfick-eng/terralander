#!/usr/bin/env python3
"""Karte eines gespeicherten Flugs neu zeichnen: python karte.py flug_A_leer"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ansicht3d import save_view
from heightmap import HeightMap
from objekte import find_all, table

for folder in map(Path, sys.argv[1:]):
    data = np.load(folder / "modell.npz")
    hmap = HeightMap.__new__(HeightMap)
    hmap.xs, hmap.ys, hmap.h = data["xs"], data["ys"], data["h"]
    hmap.cell = hmap.xs[1] - hmap.xs[0]
    track = np.genfromtxt(folder / "modell_messpunkte.csv", delimiter=",", names=True)
    path = [SimpleNamespace(t=p["t"], x=p["x"], y=p["y"], z=p["z"], h=p["gelaendehoehe"])
            for p in track]
    spot = hmap.find_spot(radius=0.10, min_height=0.05)
    objects = find_all(hmap, path)
    print("\n".join(table(objects)))
    hmap.save(folder / "modell", spot, path)
    save_view(folder / "modell_3d.html", hmap, spot, path, f"TerraLander: {folder.resolve().name}", objects)
    print(folder / "modell_3d.html")
