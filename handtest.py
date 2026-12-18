#!/usr/bin/env python3
"""Handtest: Sensoren aufzeichnen, während die Drohne getragen wird. Motoren bleiben aus.

  python handtest.py NAME [--seconds 40]     -> handtest/NAME.csv
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

from drone import RealDrone

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("name")
p.add_argument("--seconds", type=float, default=40)
p.add_argument("--wait", type=float, default=120, help="so lange auf das Anheben warten")
p.add_argument("--uri", default=os.environ.get("CFLIB_URI", "radio://0/80/2M/E7E7E7E7E7"))
a = p.parse_args()

with RealDrone(a.uri) as drone:     # nie arm() oder goto(): die Motoren bleiben aus
    print("Bereit. Aufnahme startet beim Anheben.", flush=True)
    samples, deadline, lifted = [], time.time() + a.wait, None
    while lifted is None or time.time() - lifted < a.seconds:
        samples += drone.wait()
        if lifted is None:
            if np.median([s.range for s in samples[-20:]]) > 0.10:
                lifted = time.time()
                print("Angehoben, Aufnahme läuft.", flush=True)
            elif time.time() > deadline:
                raise SystemExit("Nicht angehoben, keine Aufnahme.")
            else:
                samples = samples[-500:]    # 5 s Stillstand davor behalten

out = Path("handtest") / f"{a.name}.csv"
out.parent.mkdir(exist_ok=True)
np.savetxt(out, np.array(samples, float), delimiter=",", header=",".join(samples[0]._fields),
           comments="", fmt="%.4f")
print(f"Fertig: {out}, {len(samples)} Werte")
