"""Eigene Höhe über dem Boden live mitrechnen, ohne auf Objekte unter der Drohne hereinzufallen."""


class HeightTracker:
    """Höhe und Steiggeschwindigkeit nur aus dem Abstandssensor.

    Bei eingefrorenem Schub ändert sich die Höhe langsam und gleichmäßig, an Objektkanten
    ändert sich der Abstand dagegen schnell. Schnelle Änderungen gelten als Gelände.
    (Der Beschleunigungssensor hilft nicht: Sein Nullpunkt wandert zu stark.)
    """
    JUMP = 0.02         # m, größere Abweichung von der Vorhersage = Geländekante
    FLOOR = 0.035       # m, so nah an der Vorhersage ohne Objekt zählt es wieder als Boden
    GAIN_Z, GAIN_V = 8.0, 16.0     # 1/s, 1/s²
    VMAX = 0.30         # m/s, schneller steigt sie mit eingefrorenem Schub nicht

    def __init__(self, hover):
        """`hover`: Messwerte vom ruhigen Schweben über freiem Boden direkt davor."""
        ranges = [s.range for s in hover[-20:]]
        self.z, self.v, self.ground, self.t = sum(ranges) / len(ranges), 0.0, 0.0, hover[-1].t

    def update(self, s):
        dt = min(max(s.t - self.t, 0.0), 0.05)
        self.t = s.t
        self.z += self.v * dt
        if self.ground and abs(s.range - self.z) < self.FLOOR:
            self.ground = 0.0
        error = s.range + self.ground - self.z
        if abs(error) > self.JUMP:
            self.ground = max(self.z - s.range, 0.0)
            # Abstand größer als je erklärbar: Dann ist sie wirklich höher als gedacht.
            error = max(s.range - self.z, 0.0)
        self.z += self.GAIN_Z * error * dt
        self.v = min(max(self.v + self.GAIN_V * error * dt, -self.VMAX), self.VMAX)
        return self.z
