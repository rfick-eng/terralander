"""Höhenmodell aus Messpunkten, Landeplatzsuche und Export."""
from collections import namedtuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

Spot = namedtuple("Spot", "x y height clearance")


class HeightMap:
    def __init__(self, points, bounds, cell=0.05, radius=0.08):
        x0, x1, y0, y1 = bounds
        self.cell = cell
        self.xs = np.arange(x0, x1 + cell / 2, cell)
        self.ys = np.arange(y0, y1 + cell / 2, cell)
        self.h = np.full((len(self.xs), len(self.ys)), np.nan)
        data = np.array([(p.x, p.y, p.h) for p in points if np.isfinite(p.h)])
        if len(data) == 0:
            return
        tree = cKDTree(data[:, :2])
        for i, x in enumerate(self.xs):
            for j, y in enumerate(self.ys):
                near = tree.query_ball_point((x, y), radius)
                if len(near) >= 3:
                    self.h[i, j] = np.median(data[near, 2])

    def exclude(self, x, y, radius):
        """Bereich für die Landeplatzsuche sperren."""
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.blocked = getattr(self, "blocked", False) | (np.hypot(X - x, Y - y) <= radius)

    def find_spot(self, radius, tolerance=0.06, min_height=0.10, core=0.05):
        """Höchste Fläche mit mindestens `radius` Abstand zum Rand in alle Richtungen.

        Auf dieser Fläche wird der Punkt mit dem größten Randabstand gewählt.
        Gibt None zurück, wenn nur der Boden in Frage kommt.
        """
        n = int(np.ceil(core / self.cell))
        gx, gy = np.mgrid[-n:n + 1, -n:n + 1] * self.cell
        disc = np.hypot(gx, gy) <= core + 1e-9
        pad = np.pad(self.h, n, constant_values=np.nan)
        level = np.full(self.h.shape, np.nan)
        clear = np.zeros(self.h.shape)
        for i, j in np.ndindex(self.h.shape):
            patch = pad[i:i + 2 * n + 1, j:j + 2 * n + 1][disc]
            if np.isfinite(patch).all() and np.ptp(patch) <= tolerance:
                top = np.median(patch)
                # Bei flachen Objekten muss die Toleranz kleiner sein als ihre Höhe.
                limit = float(np.clip(0.4 * top, 0.02, tolerance))
                if top >= min_height and np.ptp(patch) <= limit:
                    level[i, j] = top
                    clear[i, j] = self._clearance(i, j, top, limit)
        ok = (clear >= radius) & ~np.broadcast_to(getattr(self, "blocked", False), clear.shape)
        if not ok.any():
            return None
        group = ok & (level >= level[ok].max() - min(0.04, 0.12 * level[ok].max()))
        dist = np.where(group, clear, 0)
        best = dist.max()
        # Mitte aller fast gleich guten, zusammenhängenden Zellen.
        labels, _ = ndimage.label(dist >= best - 0.6 * self.cell)
        cells = np.argwhere(labels == labels[np.unravel_index(dist.argmax(), dist.shape)])
        i, j = min(cells, key=lambda c: np.sum((c - cells.mean(0)) ** 2))
        return Spot(float(self.xs[i]), float(self.ys[j]), float(level[i, j]), float(best))

    def center_of(self, spot):
        """Schwerpunkt der Fläche um `spot`: genauer als das 5-cm-Raster."""
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        near = np.hypot(X - spot.x, Y - spot.y) <= spot.clearance + 0.12
        labels, _ = ndimage.label(near & (self.h > 0.6 * spot.height))
        body = labels == labels[np.abs(self.xs - spot.x).argmin(), np.abs(self.ys - spot.y).argmin()]
        x, y = float(X[body].mean()), float(Y[body].mean())
        # Bei verwinkelten Flächen kann der Schwerpunkt am Rand liegen: dann beim Punkt bleiben.
        return spot._replace(x=x, y=y) if np.hypot(x - spot.x, y - spot.y) < 0.08 else spot

    def _clearance(self, i, j, top, tolerance, reach=0.6):
        """Kleinster Abstand zum Flächenrand über 16 Richtungen.

        Der Messkegel verschmiert Kanten. Als Rand gilt deshalb die Stelle, an der
        die Höhe halb auf das Niveau der nächsten Fläche daneben gefallen ist.
        """
        dist = np.arange(0, reach, self.cell / 2)
        phi = np.linspace(0, 2 * np.pi, 16, endpoint=False)[:, None]
        rays = ndimage.map_coordinates(
            self.h, [i + np.cos(phi) * dist / self.cell, j + np.sin(phi) * dist / self.cell],
            order=1, cval=np.nan)
        result = reach
        for ray in rays:
            off = ~(np.abs(ray - top) <= tolerance)     # auch nan = unbekannt
            if not off.any():
                continue
            k = int(off.argmax())
            rest = ray[k:]
            if np.isfinite(rest[0]) and rest[0] < top:
                unknown = np.isnan(rest)
                rest = rest[:unknown.argmax()] if unknown.any() else rest
                flat = [m for m in range(len(rest) - 2) if np.ptp(rest[m:m + 3]) < 0.03]
                beside = rest[flat[0]] if flat else rest.min()
                below = rest <= (top + beside) / 2
                k += int(below.argmax()) if below.any() else 0
            result = min(result, dist[k])
        return result

    def save(self, prefix, spot=None, path=None):
        """Schreibt <prefix>.npz (Daten), .obj (3D-Modell) und .png (Ansicht)."""
        np.savez(f"{prefix}.npz", xs=self.xs, ys=self.ys, h=self.h)
        nx, ny = self.h.shape
        with open(f"{prefix}.obj", "w") as f:
            for i, j in np.ndindex(nx, ny):
                f.write(f"v {self.xs[i]:.3f} {self.ys[j]:.3f} "
                        f"{np.nan_to_num(self.h[i, j]):.3f}\n")
            for i, j in np.ndindex(nx - 1, ny - 1):
                a = i * ny + j + 1
                f.write(f"f {a} {a + ny} {a + ny + 1} {a + 1}\n")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(13, 5.5), layout="constrained")
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        # Feste Mindestskala, sonst sehen Millimeter Messrauschen wie ein Gebirge aus.
        peak = np.nanmax(self.h) if np.isfinite(self.h).any() else 0.0
        scale = dict(cmap="viridis", vmin=0, vmax=max(0.20, peak))
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        ax.plot_surface(X, Y, self.h, rstride=1, cstride=1, **scale)
        ax.set(xlabel="x [m]", ylabel="y [m]", zlabel="Höhe [m]", title="Höhenmodell")
        ax.set_zlim(0, scale["vmax"])
        ax.set_box_aspect((np.ptp(self.xs), np.ptp(self.ys), scale["vmax"]))
        ax = fig.add_subplot(1, 2, 2)
        im = ax.pcolormesh(X, Y, self.h, shading="nearest", **scale)
        fig.colorbar(im, ax=ax, label="Höhe [m]")
        if path is not None:
            ax.plot([p.x for p in path], [p.y for p in path], color="white", lw=0.6, alpha=0.6)
        if spot:
            ax.plot(spot.x, spot.y, "x", color="red", ms=12, mew=3)
            ax.set_title(f"Landeplatz: {spot.height:.2f} m hoch")
        else:
            ax.set_title(f"Kein Landeplatz, höchster Punkt {peak * 100:.0f} cm")
        ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal")
        fig.savefig(f"{prefix}.png", dpi=130)
        plt.close(fig)
