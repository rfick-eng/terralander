"""Ablauf: starten, Bereich abfliegen, Modell bauen, Ziel nachmessen, landen."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ansicht3d import save_view
from drone import TICK, LinkLost, NotReady
from heightmap import HeightMap
from hoehe import HeightTracker
from objekte import find_all, table
import rechteck
from terrain import Sample, estimate_terrain


@dataclass
class Config:
    size_x: float = 0.4          # m nach vorne
    size_y: float = 0.4          # m nach links (negativ = nach rechts)
    max_obstacle: float = 0.40   # m, höchstes Objekt im Bereich
    speed: float = 0.3           # m/s
    spacing: float = 0.15        # m zwischen den Bahnen
    landing_radius: float = 0.10  # m, freier Kreis um den Landepunkt
    beam_margin: float = 0.10    # Kanten erscheinen um ca. Faktor * Flughöhe zu breit
    vbat_return: float = 3.2     # V unter Last: zurück zum Start
    vbat_land: float = 3.0       # V unter Last: sofort landen
    max_survey_time: float = 180  # s
    land_on_target: bool = True
    remeasure: bool = False      # Ziel vor dem Landen kreuzweise nachmessen
    target_size: tuple = None    # m, bekannte Maße des Landeobjekts
    direct_radius: float = 0.125  # m, Mindestabstand zum Rand ohne Nachmessen
    offset: tuple = (0.0, 0.0)   # m, Landepunkt nach vorne/links verschieben
    min_height: float = 0.10     # m, flachere Flächen zählen als Boden
    hold_height: bool = False    # Höhenregler auf den Bahnen einfrieren (siehe _frozen_line)
    turn: bool = False           # auf jeder Bahn mit der Nase voraus fliegen
    out: str = "ergebnis"

    @property
    def height(self):
        """Flughöhe über dem Untergrund, mit 35 cm Luft über dem höchsten Objekt."""
        return self.max_obstacle + 0.35


class Abort(Exception):
    """Mission abbrechen; go_home=False heißt: sofort hier landen."""

    def __init__(self, reason, go_home=False):
        super().__init__(reason)
        self.go_home = go_home


class Crash(Exception):
    pass


def lawnmower(bounds, spacing, along_x=True):
    x0, x1, y0, y1 = bounds
    a0, a1, b0, b1 = (x0, x1, y0, y1) if along_x else (y0, y1, x0, x1)
    out = []
    for k, b in enumerate(np.linspace(b0, b1, max(int(np.ceil((b1 - b0) / spacing)) + 1, 2))):
        for a in ((a0, a1) if k % 2 == 0 else (a1, a0)):
            out.append((a, b) if along_x else (b, a))
    return out


LINE_SPEED = 0.75           # m/s auf eingefrorenen Bahnen: schnell, damit wenig Zeit zum Driften
MAX_CROSS = 2                # so oft wird das Ziel höchstens kreuzweise überflogen
MAX_FROZEN = 3.2            # s, danach wird der Höhenregler auf jeden Fall wieder eingeschaltet
TAKEOFF_THRUST = 44000      # Startwert; den genauen Schwebeschub misst das Programm selbst
STEER_P, STEER_D = 6000, 5000   # Schub je m und je m/s, siehe _steer_height
STEER_MAX = 1000            # ca. 2 % des Schwebeschubs
FOLLOW_TIME = 0.5           # s, normaler Nachlauf hinter dem Sollwert
RAMP = 0.5                  # s, Anfahren auf eingefrorenen Bahnen
YAW_RATE = 150              # Grad/s beim Umdrehen am Bahnende
RETURN_SPEED = 0.15         # m/s, so sanft geht es nach einer Bahn auf die Sollhöhe zurück
THRUST_RANGE = 40000, 56000  # plausibler Schwebeschub


class Mission:
    def __init__(self, drone, cfg, say=print):
        self.d, self.cfg, self._print = drone, cfg, say
        self.messages = []
        self.samples = []
        self.setpoints = []  # t, x, y, z, Höhenregler eingefroren
        self.frozen = False
        self.frozen_ticks = 0
        self.returning = False   # Sollhöhe wandert gerade zurück auf cfg.height
        self.thrust_base = None
        self.tracker = None      # HeightTracker, nur auf eingefrorenen Bahnen
        self.steer = []          # Schubkorrekturen auf der laufenden Bahn
        self.lanes = 0
        self.expected = None     # wo die Drohne bei normalem Nachlauf sein müsste
        self.cmd = np.zeros(3)
        self.yaw = self.yaw_goal = 0.0      # Grad, wandert mit YAW_RATE zum Ziel
        self.yaw_calm = 0        # Takte seit dem Ende der letzten Drehung
        self.last = None
        self.low = 0
        self.blocked = 0
        self.guard = True   # Akku-/Positionsüberwachung; bei Abbruchlandung aus

    def say(self, text):
        self.messages.append(f"{self.last.t if self.last else 0:.2f}  {text}")
        self._print(text)

    # ---- Fliegen ----
    def tick(self):
        self._adjust_height()
        gap = self.yaw_goal - self.yaw
        self.yaw_calm = self.yaw_calm + 1 if gap == 0 else 0
        self.yaw += float(np.clip(gap, -YAW_RATE * TICK, YAW_RATE * TICK))
        self.d.goto(*self.cmd, self.yaw)
        for s in self.d.wait():
            self.samples.append(s)
            self.last = s
            if self.frozen and self.tracker:
                self.tracker.update(s)
        s = self.last
        if self.frozen and self.tracker:
            self._steer_height()
        self.setpoints.append((s.t, *self.cmd, self.frozen))
        # Im Flug hängt die Drohne dem Sollwert normal um ca. 0,5 s hinterher (gemessen:
        # 36 cm bei 0,6 m/s). Der Abstandswächter vergleicht deshalb mit diesem Nachlauf.
        if self.expected is None:
            self.expected = np.array([s.x, s.y])
        self.expected += (self.cmd[:2] - self.expected) * TICK / FOLLOW_TIME
        if s.tumbled:
            raise Crash("Drohne ist umgekippt oder abgestürzt")
        # Sollhöhe längst erreicht, aber der Sensor meldet "am Boden": Er ist verdeckt (z.B.
        # angesaugtes Papier). Die Drohne würde mit immer mehr Schub blind weitersteigen.
        self.blocked = self.blocked + 1 if self.cmd[2] > 0.25 and not s.range > 0.04 else 0
        if self.blocked * TICK >= 0.6:
            raise Crash(f"Abstandssensor verdeckt oder nicht abgehoben ({s.range:.2f} m)")
        if self.frozen:
            self.frozen_ticks += 1
            if (self.frozen_ticks * TICK > MAX_FROZEN
                    or not 0.20 < s.range < self.cfg.height + 0.25):
                self.say(f"  Höhenregler vorzeitig wieder an (Abstand {s.range:.2f} m)")
                self._freeze(False)
        if not self.guard:
            return
        if np.hypot(s.x - self.expected[0], s.y - self.expected[1]) > 0.4:
            raise Abort("Position weicht mehr als 0,4 m von der erwarteten ab")
        self.low = self.low + 1 if s.vbat < self.cfg.vbat_return else 0
        if self.low * TICK > 1.0:
            raise Abort(f"Akku schwach ({s.vbat:.2f} V)", go_home=s.vbat > self.cfg.vbat_land)

    def face(self, dx, dy):
        """Nase in Flugrichtung drehen (nur mit cfg.turn), geschieht nebenher in tick().

        Am vorderen Ende dreht sie links herum, am hinteren zurück: wie eine Wende, und die
        Drehungen summieren sich nicht auf.
        """
        if self.cfg.turn:
            self.yaw_goal = 180.0 if dx < 0 and abs(dy) < 1e-6 else float(
                np.degrees(np.arctan2(dy, dx)))

    def move(self, x, y, z=None, speed=None, ramp=0.0):
        goal = np.array([x, y, self.cmd[2] if z is None else z], float)
        start = self.cmd.copy()
        way, speed = np.linalg.norm(goal - start), speed or self.cfg.speed
        ramp = min(ramp, way / speed)
        n = int(np.ceil((way / speed + ramp / 2) / TICK))
        if z is not None:
            self.returning = False
        for k in range(1, n + 1):
            # Ohne z nur x/y setzen: Die Höhe führt gerade womöglich _adjust_height nach.
            t = k * TICK
            done = speed * (t * t / (2 * ramp) if t < ramp else t - ramp / 2)
            part = min(done / way, 1.0) if k < n else 1.0
            axes = 2 if z is None else 3
            self.cmd[:axes] = (start + (goal - start) * part)[:axes]
            self.tick()

    def hold(self, seconds):
        for _ in range(int(seconds / TICK)):
            self.tick()

    def terrain(self):
        """Gelände aus dem bisherigen Flug berechnen, dabei weiter schweben."""
        samples = list(self.samples)
        return self.d.background(lambda: estimate_terrain(samples), self.tick)

    def takeoff(self):
        if self.cfg.hold_height:
            self.thrust_base = TAKEOFF_THRUST
            self.d.set_thrust_base(self.thrust_base)
        self.d.arm()
        # Senkrecht über der geschätzten Position starten, nicht über (0, 0): Schon ein paar
        # cm Abweichung am Boden lassen die Drohne sonst beim Abheben seitlich wegkippen.
        here = self.d.wait()[-1]
        # Gleich mit 20 cm Sollhöhe beginnen: Bei langsamer Rampe kriecht sie fast 1 s lang
        # dicht über dem Boden, wo Flow- und Abstandssensor unbrauchbar sind.
        self.cmd = np.array([here.x, here.y, 0.20])
        self.move(here.x, here.y, self.cfg.height)
        self.hold(2.5)   # Beschleunigungs-Bias einschwingen lassen
        if abs(self.last.range - self.cfg.height) > 0.15:
            raise Abort(f"Flughöhe stimmt nicht (Sensor: {self.last.range:.2f} m)")
        if self.cfg.hold_height:
            # In kleinen Schritten, damit der Regler den Unterschied nebenbei ausgleicht.
            for _ in range(60):
                thrust = self._tare_thrust(limit=100)
                self.tick()
            self.say(f"Schwebeschub {thrust:.0f}")

    # ---- Höhenregler einfrieren ----
    # Über einer Kiste sinkt der gemessene Abstand, und der Regler würde Schub geben. Auf den
    # Bahnen bleibt der Schub deshalb auf dem vorher gemessenen Schwebewert stehen. Seitlich
    # wird normal weitergeregelt. Am Bahnende (freier Boden!) regelt sie die Höhe nach.
    def _freeze(self, on):
        if on:
            self.frozen, self.frozen_ticks = True, 0
        else:
            self.returning = self.frozen or self.returning
        self.d.freeze_height(on)
        self.frozen = on

    def _adjust_height(self):
        """Sollhöhe nachführen, damit der Regler nach dem Einfrieren nicht ruckartig eingreift.

        Eingefroren folgt sie der gemessenen Höhe: Sonst sammelt die Firmware den Fehler
        weiter auf und holt ihn am Bahnende auf einen Schlag nach.
        """
        if self.frozen:
            self.cmd[2] = np.clip(self.last.range, 0.30, self.cfg.height + 0.25)
        elif self.returning:
            gap = self.cfg.height - self.cmd[2]
            self.cmd[2] += np.clip(gap, -RETURN_SPEED * TICK, RETURN_SPEED * TICK)
            self.returning = abs(gap) > RETURN_SPEED * TICK

    def _tare_thrust(self, limit, gain=1.0):
        """Grundschub um höchstens `limit` an den gemessenen Schwebeschub annähern."""
        thrust = self.d.measure_thrust()
        if thrust is None or not THRUST_RANGE[0] < thrust < THRUST_RANGE[1]:
            raise Abort(f"Schwebeschub unplausibel ({thrust})", go_home=True)
        self.thrust_base += float(np.clip(gain * (thrust - self.thrust_base), -limit, limit))
        self.d.set_thrust_base(self.thrust_base)
        return thrust

    def _settle_height(self):
        """Warten, bis die Sollhöhe ruhig gehalten wird, dann den Schub tarieren."""
        for k in range(int(4.5 / TICK)):
            self.tick()
            last = self.samples[-20:]
            recent = [s.range for s in last]
            # Auch seitlich ruhig: Sonst pendelt sie auf der Bahn weiter und die Abstände
            # zwischen den Bahnen werden ungleich. Strenger als 4-6 cm wird sie im echten Flug
            # aber kaum ruhig und wartet nur unnötig (3,6 s statt 0,9 s je Bahn).
            aside = [np.hypot(s.x - self.cmd[0], s.y - self.cmd[1]) for s in last]
            if (k * TICK > 0.6 and self.yaw_calm * TICK >= 0.3 and not self.returning and max(recent) - min(recent) < 0.04
                    and abs(np.mean(recent) - self.cfg.height) < 0.06 and max(aside) < 0.06):
                break
        # Der Schwebeschub ist im Flug fast konstant, eine Einzelmessung streut um 0,3-0,6 %.
        # Deshalb nur anteilig übernehmen, das mittelt über die Bahnen.
        if self.lanes == 0:      # danach ist der Schub aus den Bahnen selbst genauer
            self._tare_thrust(limit=400, gain=0.3)

    def _steer_height(self):
        """Auf der Bahn die Höhe sanft über den Grundschub halten.

        Der Regler der Firmware würde jedem Objekt nachsteigen. HeightTracker rechnet Objekte
        heraus, deshalb regelt hier das Programm, langsam und mit begrenztem Eingriff.
        """
        wanted = (STEER_P * (self.cfg.height - self.tracker.z) - STEER_D * self.tracker.v)
        self.steer.append(float(np.clip(wanted, -STEER_MAX, STEER_MAX)))
        # Höchstens 10-mal je Sekunde und nie auf Vorrat, um den Funk nicht zu belasten.
        if len(self.steer) % 2 == 0 and not self.d.param_busy():
            self.d.set_thrust_base(self.thrust_base + self.steer[-1])

    def _frozen_line(self, x, y):
        self.face(x - self.cmd[0], y - self.cmd[1])
        self._settle_height()
        self.tracker, self.steer = HeightTracker(self.samples[-20:]), []
        self._freeze(True)
        try:
            self.move(x, y, speed=LINE_SPEED, ramp=RAMP)
            for _ in range(int(0.8 / TICK)):    # die Drohne läuft dem Sollwert etwas nach
                if np.hypot(self.last.x - x, self.last.y - y) < 0.08:
                    break
                self.tick()
        finally:
            self._freeze(False)
            self.tracker = None
            self.lanes += 1
            if self.steer:      # mittlere Korrektur für die nächste Bahn übernehmen
                self.thrust_base += 0.5 * float(np.mean(self.steer))
            self.d.set_thrust_base(self.thrust_base)

    def scan(self, bounds, spacing, along_x=True, hold_height=False):
        waypoints = lawnmower(bounds, spacing, along_x)
        # An dem Ende anfangen, das näher an der Drohne liegt.
        if (np.hypot(*(np.array(waypoints[-1]) - self.cmd[:2]))
                < np.hypot(*(np.array(waypoints[0]) - self.cmd[:2]))):
            waypoints.reverse()
        self.move(*waypoints[0])
        self.hold(0.5)
        first = self.last.t
        for k, (x, y) in enumerate(waypoints):
            if k + 1 < len(waypoints) and k % 2 == 0:     # schon beim Seitenschritt umdrehen
                self.face(waypoints[k + 1][0] - x, waypoints[k + 1][1] - y)
            if hold_height and np.hypot(x - self.cmd[0], y - self.cmd[1]) > 0.25:
                self._frozen_line(x, y)
            else:
                self.move(x, y)
        # Ohne Messwerte danach ist die Höhe am Ende der letzten Bahn unsicher, dort
        # erschienen sonst Objekte, die es nicht gibt.
        self.hold(1.3 if hold_height else 0.3)
        last = self.last.t - (0.6 if hold_height else 0.0)
        return [p for p in self.terrain() if first <= p.t <= last]

    def land(self, watch_edge=0.0):
        """Senkrecht landen. False, wenn der Abstand dabei um mehr als watch_edge wächst."""
        self.returning = False
        x, y, top = self.cmd
        while self.cmd[2] > 0.0:
            self.cmd[2] = max(self.cmd[2] - 0.2 * TICK, 0.0)
            self.tick()
            # Im Sinkflug darf der Abstand nicht wachsen, sonst ist unten eine Kante.
            recent = [s.range for s in self.samples[-30:]]
            if watch_edge and self.last.range > min(recent) + watch_edge:
                self.say("  Kante unter der Drohne, steige wieder")
                self.move(x, y, top)
                self.hold(0.5)
                return False
        for _ in range(int(1.0 / TICK)):
            if self.last.range < 0.04:
                break
            self.tick()
        self.d.stop()
        return True

    # ---- Ablauf ----
    def required_radius(self, height):
        return self.cfg.landing_radius + self.cfg.beam_margin * height

    def survey_bounds(self):
        c = self.cfg
        return 0.0, c.size_x, min(0.0, c.size_y), max(0.0, c.size_y)

    def survey_time(self):
        w = np.array(lawnmower(self.survey_bounds(), self.cfg.spacing))
        return float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() / self.cfg.speed)

    def run(self):
        """Gibt den Landeplatz zurück, oder None bei Landung am Boden."""
        if self.survey_time() > self.cfg.max_survey_time:
            raise ValueError(f"Bereich zu groß: {self.survey_time():.0f} s Scan, "
                             f"erlaubt {self.cfg.max_survey_time:.0f} s")
        try:
            return self._fly()
        except (Abort, KeyboardInterrupt) as e:
            self.say(f"ABBRUCH: {e or 'Strg+C'} (nochmal Strg+C = Motoren aus)")
            self._bail_out(getattr(e, "go_home", False))
        except Crash as e:
            self.d.emergency_stop()
            self.say(f"NOTAUS: {e}")
        except NotReady as e:
            self.d.stop()
            self.say(f"KEIN START: {e}")
        except LinkLost as e:
            self.say(f"FUNK VERLOREN: {e}")
            self._land_blind()
        except BaseException:
            self._bail_out(False)
            raise
        finally:
            self._save_raw()
        return None

    def _land_blind(self):
        """Ohne Messwerte landen.

        Oft kommen nur keine Daten mehr an, Befehle aber schon. Dann regelt die Drohne selbst
        weiter. Die Motoren hier sofort auszuschalten, ließe sie aus voller Höhe abstürzen.
        """
        if self.last is None or self.cmd[2] <= 0:
            self.d.stop()
            return
        try:
            self.d.freeze_height(False)
            self.frozen = False
            self.cmd = np.array([self.last.x, self.last.y, min(self.cmd[2], self.cfg.height)])
            self.say("Lande ohne Messwerte.")
            for k in range(int((self.cmd[2] / 0.2 + 1.0) / TICK)):
                self.cmd[2] = max(self.cmd[2] - 0.2 * TICK, 0.0)
                self.d.goto(*self.cmd, self.yaw)
                self.d.pause()
            self.d.stop()
        except BaseException as e:
            self.d.emergency_stop()
            self.say(f"NOTAUS: {type(e).__name__} {e}")

    def _save_raw(self):
        """Rohdaten immer sichern, auch nach Abbruch: Grundlage zum Nachjustieren."""
        out = Path(self.cfg.out)
        flight = list(getattr(self.d, "flight_data", []))
        out.mkdir(parents=True, exist_ok=True)
        (out / "meldungen.txt").write_text("\n".join(self.messages) + "\n", encoding="utf-8")
        for name, header, rows in [
                ("rohdaten", Sample._fields, self.samples),
                ("sollwerte", ("t", "x", "y", "z", "eingefroren"), self.setpoints),
                ("flugdaten", ("t", *getattr(self.d, "flight_vars", [])), flight)]:
            if rows:
                out.mkdir(parents=True, exist_ok=True)
                np.savetxt(out / f"{name}.csv", np.array(rows, float), delimiter=",",
                           header=",".join(header), comments="", fmt="%.4f")

    def _bail_out(self, go_home):
        self.guard = False
        self.yaw_goal = self.yaw     # nicht weiterdrehen
        try:
            self._freeze(False)
            if go_home:
                self.move(0, 0, self.cfg.height, speed=0.4)
            elif self.last is not None:
                self.cmd = np.array([self.last.x, self.last.y,
                                     min(self.cmd[2], self.cfg.height)])
            self.land()
        except BaseException as e:
            self.d.emergency_stop()
            self.say(f"NOTAUS: {type(e).__name__} {e}")

    def _home(self):
        self.say("Fliege zurück und lande am Startpunkt.")
        self.move(0, 0, self.cfg.height)
        self.hold(0.5)
        self.land()

    def _fly(self):
        c = self.cfg
        out = Path(c.out)
        out.mkdir(parents=True, exist_ok=True)
        self.say(f"Start, Flughöhe {c.height:.2f} m, Scan dauert ca. {self.survey_time():.0f} s")
        self.takeoff()
        points = self.scan(self.survey_bounds(), c.spacing, hold_height=c.hold_height)
        hmap = HeightMap(points, self.survey_bounds())
        # Mit hold_height misst _center_on die Fläche vor dem Landen noch genau aus.
        self.objects = find_all(hmap, points)
        self.say("\n".join(["Gefundene Objekte:", *table(self.objects)] if self.objects
                           else ["Keine Objekte gefunden."]))
        radius = (self.required_radius(c.height) if not c.hold_height
                  else c.landing_radius if c.remeasure else c.direct_radius)
        spot = hmap.find_spot(radius, min_height=c.min_height)
        if spot is None:
            self.say("Keine ausreichend große erhöhte Fläche gefunden.")
        else:
            self.say(f"Beste Fläche: x={spot.x:.2f} y={spot.y:.2f} Höhe={spot.height:.2f} m")
        if spot is None or not c.land_on_target:
            self._home()
            self._save(hmap, out / "modell", spot, points)
            return None

        if c.hold_height and not c.remeasure:
            # Direkt aus den Bahndaten landen: kurze Wege, also wenig Zeit zum Driften.
            spot = hmap.center_of(spot)
            self.say(f"Fliege direkt zur Mitte: x={spot.x:.2f} y={spot.y:.2f}")
            self.move(spot.x, spot.y)
            self.hold(0.5)
            if self._steady() and self.land(watch_edge=float(np.clip(spot.height / 2, 0.03, 0.06))):
                self.say(f"Gelandet auf {spot.height:.2f} m Höhe.")
                self._save(hmap, out / "modell", spot, points)
                return spot
            self.say("Landung abgebrochen.")
            self._home()
            self._save(hmap, out / "modell", None, points)
            return None

        for attempt in range(3 if c.hold_height else 2):
            fine = self._center_on(points, hmap.center_of(spot)) if c.hold_height else self._refine(spot)
            if fine is None:
                if not c.hold_height or attempt == 2:
                    break
                hmap.exclude(spot.x, spot.y, 0.12)
                spot = hmap.find_spot(radius, min_height=c.min_height)
                if spot is None:
                    break
                self.say(f"Ungeeignet, nächste Fläche: x={spot.x:.2f} y={spot.y:.2f} "
                         f"Höhe={spot.height:.2f} m")
                continue
            fine = fine._replace(x=fine.x + c.offset[0], y=fine.y + c.offset[1])
            self.say(f"Nachgemessen: x={fine.x:.2f} y={fine.y:.2f} Höhe={fine.height:.2f} m")
            self.move(fine.x, fine.y)
            self.hold(1.0)
            if not self._steady():
                self.say("  Schwebt nicht ruhig genug über dem Ziel")
                break
            if self.land(watch_edge=float(np.clip(fine.height / 2, 0.03, 0.06))):
                self.say(f"Gelandet auf {fine.height:.2f} m Höhe.")
                self._save(hmap, out / "modell", fine, points)
                return fine
            spot = fine
        self.say("Ziel ließ sich nicht bestätigen.")
        self._home()
        self._save(hmap, out / "modell", None, points)
        return None

    def _steady(self):
        """Warten, bis die Drohne ruhig über dem Ziel steht.

        Ein Pendeln von 4-7 cm ist im echten Flug normal. Bleibt sie dabei im Mittel über dem
        Ziel, darf sie nach 4 s trotzdem landen. Nur echtes Schaukeln oder Abdriften zählt.
        """
        calm, aside = 0, []
        for _ in range(int(4.0 / TICK)):
            self.tick()
            recent = [s.range for s in self.samples[-50:]]
            aside.append((self.last.x - self.cmd[0], self.last.y - self.cmd[1]))
            calm = calm + 1 if (np.hypot(*aside[-1]) < 0.055
                                and max(recent) - min(recent) < 0.06) else 0
            if calm * TICK >= 0.5:
                return True
        last = np.array(aside[-40:])
        heights = [s.range for s in self.samples[-200:]]
        return bool(np.hypot(*last.mean(axis=0)) < 0.04 and np.hypot(*last.T).max() < 0.09
                    and max(heights) - min(heights) < 0.08)

    def _center_on(self, scan, spot):
        """Ziel zweimal kreuzweise überfliegen und die Position daran neu ausrichten.

        Die Positionsschätzung wandert (gemessen: bis 8 cm seit dem Scan). Die Form kommt aus
        den vielen Scanbahnen, die zwei Überflüge bestimmen nur noch die Verschiebung. Deshalb
        klappt es auch bei schräg stehenden Objekten.
        """
        def table(points):
            return np.array([(p.x, p.y, p.h) for p in points if np.isfinite(p.h)])

        shape = rechteck.fit(table(scan), spot.x, spot.y, spot.height, self.cfg.target_size)
        if shape.fehler > 0.03:
            return None
        spot = spot._replace(x=shape.x, y=shape.y)
        total = np.zeros(2)
        for attempt in range(MAX_CROSS):
            at = spot._replace(x=spot.x + float(total[0]), y=spot.y + float(total[1]))
            # Nur der jüngste Überflug zählt: Bis zum zweiten ist der erste schon verwandert.
            spans = self._cross(at)
            self.hold(1.0)      # ohne Messwerte danach ist die Höhe am Ende des Flugs unsicher
            points = self.terrain()
            fresh = [p for p in points if any(a <= p.t <= b for a, b in spans)]
            if len(fresh) < 100:
                return None
            before = total
            rest, error = rechteck.shift(shape._replace(x=at.x, y=at.y), table(fresh))
            total = total + rest
            self.say(f"  Seit dem Scan gewandert: {total[0] * 100:+.0f} cm vor/zurück, "
                     f"{total[1] * 100:+.0f} cm seitlich (Restfehler {error * 100:.1f} cm)")
            # Lag das Ziel weit daneben, schnitten die Überflüge nur seinen Rand: nochmal.
            if np.hypot(*(total - before)) < 0.05:
                break
        if error > 0.035:
            return None
        return spot._replace(x=spot.x + float(total[0]), y=spot.y + float(total[1]))

    def _cross(self, spot):
        """Quer und längs über das Ziel fliegen, Zeitspannen der beiden Bahnen zurückgeben."""
        reach = min(spot.clearance, 0.35) + 0.30
        x0, x1, y0, y1 = self.survey_bounds()
        lo = np.maximum([spot.x - reach, spot.y - reach], [x0 - 0.2, y0 - 0.2])
        hi = np.minimum([spot.x + reach, spot.y + reach], [x1 + 0.2, y1 + 0.2])
        spans = []
        for (ax, ay), (bx, by) in [((spot.x, hi[1]), (spot.x, lo[1])),
                                   ((lo[0], spot.y), (hi[0], spot.y))]:
            self.move(ax, ay)
            start = self.last.t
            self._frozen_line(bx, by)
            spans.append((start, self.last.t))
        return spans

    def _refine(self, spot):
        """Umgebung des Ziels quer zur ersten Richtung eng abfliegen (gegen xy-Drift)."""
        c = self.cfg
        r = min(spot.clearance, 0.35) + 0.20
        x0, x1, y0, y1 = self.survey_bounds()
        b = (max(spot.x - r, x0 - 0.1), min(spot.x + r, x1 + 0.1),
             max(spot.y - r, y0 - 0.1), min(spot.y + r, y1 + 0.1))
        points = self.scan(b, 0.10, along_x=False)
        fine = HeightMap(points, b, cell=0.04).find_spot(self.required_radius(c.height))
        if fine is None or abs(fine.height - spot.height) > 0.10:
            return None
        return fine

    def _save(self, hmap, prefix, spot, points):
        hmap.save(prefix, spot, points)
        save_view(f"{prefix}_3d.html", hmap, spot, points,
                  f"TerraLander: {prefix.parent.name}", self.objects)
        np.savetxt(f"{prefix}_objekte.csv", np.array(self.objects, float).reshape(-1, 6),
                   delimiter=",", header="x,y,laenge,breite,hoehe,schmal", comments="", fmt="%.3f")
        np.savetxt(f"{prefix}_messpunkte.csv", np.array(points, float), delimiter=",",
                   header="t,x,y,abstand,z,gelaendehoehe", comments="", fmt="%.4f")
        self.say(f"Gespeichert: {prefix}_3d.html, .png, .obj, .npz, _messpunkte.csv")
