"""Verbindung zur echten Crazyflie. SimDrone (sim.py) hat dieselben Methoden."""
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

from terrain import Sample

TICK = 0.05  # s zwischen zwei Sollwerten

# Schub, um den Schwebeschub zu messen, und Blickrichtung zum Prüfen. Mehr nicht: Das schont den Funk.
FLIGHT_VARS = [("stabilizer.thrust", "float"), ("stateEstimate.yaw", "float")]


# Höhenregler: normale Werte der Firmware und "eingefroren" (Schub bleibt etwa konstant).
HEIGHT_NORMAL = {"velCtlPid.vzKp": 25.0, "velCtlPid.vzKi": 15.0,
                 "posCtlPid.zKp": 2.0, "posCtlPid.zKi": 0.5}
HEIGHT_FROZEN = {"posCtlPid.zKp": 0.0, "posCtlPid.zKi": 0.0,
                 "velCtlPid.vzKi": 0.0, "velCtlPid.vzKp": 2.0}


class LinkLost(Exception):
    pass


class NotReady(Exception):
    """Startbedingungen nicht erfüllt; die Motoren sind noch aus."""


def check_still(samples, limit=0.05):
    # Als "alle im Limit" geprüft, damit auch nan durchfällt.
    if not all(abs(s.x) <= limit and abs(s.y) <= limit for s in samples):
        s = samples[-1]
        raise NotReady(f"Position läuft am Boden weg (x={s.x:.2f} y={s.y:.2f} m). Drohne ruhig auf "
                       "gemusterten, gut beleuchteten Boden stellen und neu starten.")


def check_can_fly(states):
    """Nach Not-Aus (teils auch nach einer Landung) sperrt die Firmware die Motoren."""
    if "Is locked" in states or "Can fly" not in states:
        raise NotReady("Die Firmware gibt die Motoren nicht frei. Drohne aus- und wieder "
                       f"einschalten. (Status: {', '.join(states) or 'unbekannt'})")


class RealDrone:
    def __init__(self, uri):
        cflib.crtp.init_drivers()
        self._scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache"))
        self._samples = queue.Queue()
        self.flight_vars, self.flight_data = [], []   # Zeilen: t, dann flight_vars

    def __enter__(self):
        self._scf.open_link()
        try:
            self._scf.wait_for_params()
            self.cf = self._scf.cf
            self.link_error = ""     # Grund von cflib, falls die Verbindung abreißt
            self.cf.connection_lost.add_callback(
                lambda _uri, why: setattr(self, "link_error", str(why)))
            if int(self.cf.param.get_value("deck.bcFlow2")) != 1:
                raise RuntimeError("Kein Flow-Deck v2 erkannt. Sitzt es richtig herum?")
            for name, value in HEIGHT_NORMAL.items():
                if abs(float(self.cf.param.get_value(name)) - value) > 0.01:
                    raise RuntimeError(f"{name} hat nicht den Normalwert {value}. Drohne aus- "
                                       "und wieder einschalten.")
            self._thrust_base = int(self.cf.param.get_value("posCtlPid.thrustBase"))
            self.cf.param.set_value("stabilizer.estimator", "2")  # Kalman
            self._reset_position()
            # 24 von maximal 26 Byte pro Log-Paket
            log = LogConfig("terrain", period_in_ms=10)
            for name, kind in [("stateEstimate.x", "float"), ("stateEstimate.y", "float"),
                               ("stateEstimate.z", "float"), ("stateEstimate.az", "float"),
                               ("range.zrange", "uint16_t"), ("pm.vbat", "float"),
                               ("supervisor.info", "uint16_t")]:
                log.add_variable(name, kind)
            self.cf.log.add_config(log)
            log.data_received_cb.add_callback(self._on_log)
            log.start()
            self._logs = [log]
            self._log_flight_data()
        except BaseException:
            self._scf.close_link()
            raise
        return self

    def __exit__(self, *_):
        try:
            self.stop()
            self.freeze_height(False)
            self.set_thrust_base(self._thrust_base)
            for log in self._logs:
                log.stop()
            time.sleep(0.1)
        finally:
            self._scf.close_link()

    def _log_flight_data(self):
        toc = self.cf.log.toc
        known = [v for v in FLIGHT_VARS if toc.get_element_by_complete_name(v[0])]
        for name, _ in set(FLIGHT_VARS) - set(known):
            print(f"Hinweis: {name} gibt es in dieser Firmware nicht, wird nicht gespeichert.")
        if not known:
            return
        self.flight_vars = [name for name, _ in known]
        log = LogConfig("flight", period_in_ms=20)
        for name, kind in known:
            log.add_variable(name, kind)
        self.cf.log.add_config(log)
        log.data_received_cb.add_callback(lambda t, d, _conf: self.flight_data.append(
            (t / 1000, *(d[n] for n in self.flight_vars))))
        log.start()
        self._logs.append(log)

    def _on_log(self, _t, d, _conf):
        mm = d["range.zrange"]
        self._samples.put(Sample(
            _t / 1000, d["stateEstimate.x"], d["stateEstimate.y"], d["stateEstimate.z"],
            mm / 1000 if 0 < mm < 4000 else float("nan"), d["stateEstimate.az"] * 9.81,
            d["pm.vbat"], bool(d["supervisor.info"] & (1 << 5 | 1 << 7))))  # tumbled/crashed

    def _reset_position(self, settle=2.0):
        self.cf.param.set_value("kalman.resetEstimation", "1")
        time.sleep(0.1)
        self.cf.param.set_value("kalman.resetEstimation", "0")
        time.sleep(settle)

    def _clear(self):
        while not self._samples.empty():
            self._samples.get_nowait()

    def zero_position(self):
        """Position direkt vor dem Abheben nullen und prüfen.

        Am Boden ist der Flow-Sensor fast blind, die Schätzung läuft quadratisch mit der
        Zeit weg (gemessen: 27 cm in 3 s). Deshalb hier kurz warten und sofort starten.
        """
        self._reset_position(settle=0.5)
        self._clear()
        samples = [s for _ in range(4) for s in self.wait()]
        check_still(samples)
        if not samples[-1].range < 0.06:
            raise NotReady(f"Abstand am Boden unplausibel ({samples[-1].range:.2f} m).")

    def arm(self):
        """Scharf schalten und Position nullen; danach muss sofort gestartet werden."""
        self.cf.supervisor.send_arming_request(True)
        time.sleep(1.0)
        check_can_fly(self.cf.supervisor.read_state_list())
        self.zero_position()

    def wait(self):
        """Einen Takt warten und die neuen Messwerte zurückgeben."""
        time.sleep(TICK)
        try:
            out = [self._samples.get(timeout=0.5)]
        except queue.Empty:
            raise LinkLost(f"Seit 0,5 s keine Daten von der Drohne. {self.link_error}")
        while True:
            try:
                out.append(self._samples.get_nowait())
            except queue.Empty:
                return out

    def pause(self):
        """Einen Takt warten, auch ohne Messwerte (Blindlandung)."""
        time.sleep(TICK)

    def param_busy(self):
        """Warten noch Parameter auf ihre Bestätigung?"""
        return self.cf.param.param_updater.request_queue.qsize() > 0

    def goto(self, x, y, z, yaw=0.0):
        """Sollposition; z ist der Abstand zum Untergrund, yaw in Grad gegen den Uhrzeigersinn."""
        self.cf.commander.send_position_setpoint(x, y, z, yaw)

    def measure_thrust(self):
        """Mittlerer Schub der letzten 1,5 s, None wenn zu wenig Daten da sind."""
        if "stabilizer.thrust" not in self.flight_vars:
            return None
        column = 1 + self.flight_vars.index("stabilizer.thrust")
        recent = [row[column] for row in self.flight_data[-75:]]
        return sum(recent) / len(recent) if len(recent) == 75 else None

    def set_thrust_base(self, value):
        self.cf.param.set_value("posCtlPid.thrustBase", str(int(value)))

    def freeze_height(self, frozen):
        for name, value in (HEIGHT_FROZEN if frozen else HEIGHT_NORMAL).items():
            self.cf.param.set_value(name, str(value))

    def stop(self):
        self.cf.commander.send_stop_setpoint()
        # Steuerung abgeben. Sonst wartet die Firmware auf weitere Sollwerte, meldet nach
        # 2 s einen Timeout und sperrt die Drohne bis zum Neustart.
        self.cf.commander.send_notify_setpoint_stop()

    def background(self, fn, tick):
        """fn nebenher rechnen; ohne laufende Sollwerte würde die Drohne abschalten."""
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(fn)
            while not job.done():
                tick()
            return job.result()

    def emergency_stop(self):
        for _ in range(5):
            self.cf.commander.send_stop_setpoint()
            self.cf.supervisor.send_emergency_stop()
            time.sleep(0.01)
