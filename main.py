#!/usr/bin/env python3
"""TerraLander: Bereich abfliegen, Höhenmodell bauen, auf der höchsten Fläche landen.

  python main.py sim      Simulation ohne Hardware
  python main.py check    Verbindung und Sensoren prüfen, Motoren bleiben aus
  python main.py survey   nur scannen, danach am Startpunkt landen
  python main.py fly      scannen und auf der höchsten passenden Fläche landen
"""
import argparse
import os
from pathlib import Path

from mission import Config, Mission


def unused(folder):
    """Ordnername, unter dem noch keine Flugdaten liegen: x, x_2, x_3, ..."""
    name, k = folder, 1
    while (Path(name) / "rohdaten.csv").exists():
        k += 1
        name = f"{folder}_{k}"
    return name


def check(drone):
    print("Motoren bleiben aus. Hebe die Drohne an, der Abstand muss mitgehen. Ende: Strg+C")
    try:
        while True:
            for _ in range(5):
                s = drone.wait()[-1]
            print(f"Abstand {s.range:5.2f} m  x {s.x:+.2f}  y {s.y:+.2f}  z {s.z_onboard:+.2f}  "
                  f"az {s.az:+.2f} m/s²  Akku {s.vbat:.2f} V")
    except KeyboardInterrupt:
        pass


def main():
    c = Config()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["sim", "check", "survey", "fly"])
    p.add_argument("--uri", default=os.environ.get("CFLIB_URI", "radio://0/80/2M/E7E7E7E7E7"))
    p.add_argument("--size", type=float, nargs=2, default=(c.size_x, c.size_y),
                   metavar=("VORNE", "LINKS"), help="Bereich in m (LINKS negativ = rechts)")
    p.add_argument("--max-obstacle", type=float, default=c.max_obstacle,
                   help="höchstes Objekt in m (bestimmt die Flughöhe)")
    p.add_argument("--speed", type=float, default=c.speed)
    p.add_argument("--landing-radius", type=float, default=c.landing_radius)
    p.add_argument("--min-height", type=float, default=0.05,
                   help="flachere Flächen zählen als Boden")
    p.add_argument("--remeasure", action="store_true",
                   help="Ziel vor dem Landen kreuzweise nachmessen")
    p.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), metavar=("VOR", "LINKS"),
                   help="Landepunkt in m verschieben (LINKS negativ = rechts), nur mit --remeasure")
    p.add_argument("--target-size", type=float, nargs=2, metavar=("LÄNGE", "BREITE"),
                   help="bekannte Maße des Landeobjekts in m, macht --remeasure genauer")
    p.add_argument("--spacing", type=float, default=0.10,
                   help="größter Abstand der Bahnen in m (kleiner = mehr Bahnen, längerer Flug)")
    p.add_argument("--hold-height", action="store_true",
                   help="Höhenregler auf den Bahnen einfrieren; Bahnenden müssen freier Boden sein")
    p.add_argument("--turn", action="store_true",
                   help="Experiment: am Bahnende umdrehen; driftet im echten Flug stark")
    p.add_argument("--out", default=c.out)
    p.add_argument("--seed", type=int, default=0, help="nur sim")
    p.add_argument("--blur", action="store_true", help="nur sim: stark verschmierte Kanten")
    a = p.parse_args()
    cfg = Config(size_x=a.size[0], size_y=a.size[1], max_obstacle=a.max_obstacle, speed=a.speed,
                 landing_radius=a.landing_radius, hold_height=a.hold_height, spacing=a.spacing, min_height=a.min_height, remeasure=a.remeasure, offset=a.offset, target_size=a.target_size,
                 turn=a.turn, out=a.out, land_on_target=a.mode != "survey")

    if a.mode == "sim":
        from sim import SimDrone
        drone = SimDrone([(0.1, 0.35, 0.1, 0.35, 0.15)], seed=a.seed, sensor="blend" if a.blur else "peak")
        Mission(drone, cfg).run()
        print(f"Simulation: steht wirklich auf {drone.landed_height()} m")
        return

    from drone import RealDrone
    with RealDrone(a.uri) as drone:
        if a.mode == "check":
            return check(drone)
        s = drone.wait()[-1]
        print(f"Akku {s.vbat:.2f} V. Höchstes Objekt darf {cfg.max_obstacle:.2f} m hoch sein.")
        # Im Flug bricht die Spannung um ca. 0,35 V ein, beim Abheben kurz um 0,5 V (gemessen).
        # Unter ca. 3,8 V bricht die Rückkehrgrenze (3,2 V) lange Flüge daher vorzeitig ab.
        if s.vbat < 3.5:
            raise SystemExit("Akku zu leer zum Starten (mindestens 3,5 V).")
        cfg.out = unused(cfg.out)
        print(f"Daten landen in {cfg.out}/")
        input("Bereich frei? Enter = Start, Strg+C = Abbruch ")
        Mission(drone, cfg).run()


if __name__ == "__main__":
    main()
