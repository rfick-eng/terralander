"""Vereinfachte Simulation inkl. der Eigenheit, dass die Drohne über Objekten steigt."""
import numpy as np

from terrain import Sample

# x0, x1, y0, y1, Höhe[, Drehung um die Mitte in Grad]
DEFAULT_WORLD = [
    (0.45, 0.85, 0.35, 0.75, 0.20),  # niedrige, große Kiste
    (0.95, 1.35, 0.85, 1.25, 0.32),  # höchste brauchbare Fläche
    (0.45, 0.53, 1.10, 1.18, 0.40),  # höchster Punkt, aber viel zu klein
]


class SimDrone:
    DT = 0.01

    def __init__(self, world=DEFAULT_WORLD, seed=0, sensor="blend", drift=0.02, vbat=4.1, wander=0.002):
        self.rng = np.random.default_rng(seed)
        self.world, self.sensor, self.drift = world, sensor, drift
        self.wander = wander     # m je Wurzel-s, zufälliges Wandern der Positionsschätzung
        self.t = self.vz = 0.0
        self.pos = np.zeros(3)
        self.vel = np.zeros(2)
        self.z_est = 0.0
        self.range = 0.01
        self.err = np.zeros(2)
        self.bias = self.rng.normal(0, 0.2)
        self.vbat = vbat
        self.cmd = None
        self.yaw = self.yaw_cmd = 0.0
        # Der Flow-Sensor sitzt nicht genau in der Drehachse: Drehen sieht aus wie Bewegung.
        self.flow_offset = np.random.default_rng(seed + 1000).normal(0, 0.007, 2)
        self.flying = self.crashed = self.frozen = False
        self.hover, self.base, self.vz_est = 47900.0, 36000.0, 0.0
        self.max_height = 0.0
        r, phi = np.meshgrid(np.linspace(0, 13.5, 7), np.linspace(0, 2 * np.pi, 16, False))
        self.beam = np.stack([np.tan(np.radians(r)) * np.cos(phi),
                              np.tan(np.radians(r)) * np.sin(phi)], -1).reshape(-1, 2)
        self.weight = (r * np.exp(-(r / 8) ** 2) + 1e-3).ravel()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def ground(self, xy):
        xy = np.atleast_2d(xy)
        h = np.zeros(len(xy))
        for x0, x1, y0, y1, top, *turn in self.world:
            dx, dy = xy[:, 0] - (x0 + x1) / 2, xy[:, 1] - (y0 + y1) / 2
            c, s = np.cos(np.radians(turn[0] if turn else 0)), np.sin(np.radians(turn[0] if turn else 0))
            inside = ((np.abs(dx * c + dy * s) < (x1 - x0) / 2)
                      & (np.abs(dy * c - dx * s) < (y1 - y0) / 2))
            h[inside] = np.maximum(h[inside], top)
        return h

    def _measure(self):
        d = np.maximum(self.pos[2] - self.ground(self.pos[:2] + self.beam * self.pos[2]), 0.01)
        w = self.weight / d ** 2
        if self.sensor == "blend":
            value = np.sum(w * d) / np.sum(w)
        else:  # stärkstes Echo
            levels = np.unique(d.round(3))
            value = max(levels, key=lambda v: w[np.isclose(d, v, atol=2e-3)].sum())
        return round(float(value + self.rng.normal(0, 0.003)), 3)

    def arm(self):
        self.flying = True

    def goto(self, x, y, z, yaw=0.0):
        self.cmd = np.array([x, y, z])
        self.yaw_cmd = yaw

    def stop(self):
        self.flying = False

    def pause(self):
        SimDrone.wait(self)

    def param_busy(self):
        return False

    def measure_thrust(self):
        return self.hover * (1 + self.rng.normal(0, 0.0045))

    def set_thrust_base(self, value):
        self.base = value

    def freeze_height(self, frozen):
        self.frozen = frozen

    emergency_stop = stop

    def background(self, fn, tick):
        for _ in range(10):  # reproduzierbar: feste 0,5 s Rechenzeit
            tick()
        return fn()

    def wait(self):
        out = []
        for _ in range(5):
            self._physics()
            az = self.acc + self.bias + self.rng.normal(0, 0.5)
            est = self.pos[:2] + self.err
            out.append(Sample(self.t, est[0], est[1], self.z_est,
                              self.range, az, self.vbat, self.crashed))
        return out

    def _physics(self):
        dt = self.DT
        self.t += dt
        self.vbat -= 0.0025 * dt
        self.acc = 0.0
        if self.flying and self.cmd is not None and not self.crashed:
            v = np.clip(2.0 * (self.cmd[:2] - self.pos[:2] - self.err), -0.8, 0.8)
            self.vel += (v - self.vel) * dt / 0.15
            v_cmd = np.clip(2.5 * (self.cmd[2] - self.z_est), -0.8, 0.8)
            self.acc = float(np.clip(8 * (v_cmd - self.vz), -5, 5))
            if self.frozen:  # fester Schub, nur schwache Dämpfung auf die verfälschte Schätzung
                self.acc = (self.base / self.hover - 1) * 9.81 - 0.27 * 2 * self.vz_est
            step = self.vel * dt
            self.vz += self.acc * dt
            self.bias += self.rng.normal(0, 0.02) * np.sqrt(dt)
            self.err += step * self.drift + self.rng.normal(0, self.wander, 2) * np.sqrt(dt)
            turn = (self.yaw_cmd - self.yaw + 180) % 360 - 180
            turn = float(np.clip(turn * 6, -200, 200)) * dt
            before, self.yaw = np.radians(self.yaw), self.yaw + turn
            for angle, sign in ((np.radians(self.yaw), 1), (before, -1)):
                c, s = np.cos(angle), np.sin(angle)
                self.err += sign * np.array([[c, -s], [s, c]]) @ self.flow_offset
            old = self.ground(self.pos[:2])[0]
            self.pos[:2] += step
            self.pos[2] += self.vz * dt
            new = self.ground(self.pos[:2])[0]
            if new > old and self.pos[2] < new:
                self.crashed = True  # seitlich gegen ein Objekt geflogen
            if self.pos[2] <= new:
                self.pos[2], self.vz = new, max(self.vz, 0.0)
        if int(self.t / dt) % 5 < 2:  # ca. 40 Hz
            self.range = self._measure()
        dz = (self.range - self.z_est) * dt / 0.06
        self.z_est += dz
        self.vz_est += (dz / dt - self.vz_est) * dt / 0.05
        self.max_height = max(self.max_height, self.pos[2])

    def landed_height(self):
        """Höhe der Fläche, wenn alle vier Motoren aufliegen, sonst None."""
        feet = self.pos[:2] + 0.046 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        h = self.ground(feet)
        return float(h[0]) if np.ptp(h) == 0 and abs(self.pos[2] - h[0]) < 0.05 else None
