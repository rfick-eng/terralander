"""Ganze Missionen in der Simulation. Start: .venv/bin/python -m pytest -q"""
from pathlib import Path

import numpy as np
import pytest

from drone import LinkLost, NotReady, check_can_fly, check_still
from main import unused
from mission import Config, Mission
from sim import SimDrone
from terrain import Sample, estimate_terrain

BIG = [(0.75, 1.25, 0.75, 1.25, 0.30), (0.2, 0.6, 0.9, 1.3, 0.12)]


def fly(tmp_path, world=None, hook=None, vbat=4.1, cfg=None, **kw):
    d = SimDrone(vbat=vbat, **({"world": world} if world is not None else {}), **kw)
    if hook:
        wait = d.wait
        d.wait = lambda: hook(d) or wait()
    log = []
    cfg = cfg or Config(size_x=1.5, size_y=1.5, out=str(tmp_path))
    spot = Mission(d, cfg, say=log.append).run()
    assert not d.flying and not d.crashed, log
    return d, spot, log


def at_home(d):
    return d.landed_height() == 0 and np.hypot(*d.pos[:2]) < 0.15


def test_lands_on_highest_usable_surface(tmp_path):
    """Über 80 Läufe gemessen: rund 9 von 10 richtig, sonst niedrigere Kiste oder Heimflug."""
    heights = []
    for seed in range(6):
        d, spot, log = fly(tmp_path, seed=seed, sensor="peak")
        assert d.landed_height() in (0.32, 0.20) if spot else at_home(d), log
        heights.append(d.landed_height())
    assert heights.count(0.32) >= 4, heights
    assert (tmp_path / "modell.obj").exists() and (tmp_path / "modell.png").exists()


@pytest.mark.parametrize("seed", range(4))
def test_blurred_sensor_lands_on_a_box_or_returns(tmp_path, seed):
    """Bei stark verschmierten Kanten: Heimflug oder Landung ganz auf einer Kiste.

    Bekannte Schwäche: Gelegentlich wird die niedrigere Kiste gewählt.
    """
    d, spot, log = fly(tmp_path, BIG, seed=seed, sensor="blend")
    assert d.landed_height() in (0.30, 0.12) if spot else at_home(d), log


@pytest.mark.parametrize("sensor", ["blend", "peak"])
@pytest.mark.parametrize("world", [[], [(0.7, 0.85, 0.7, 0.85, 0.35)]], ids=["leer", "zu_klein"])
def test_returns_home_without_surface(tmp_path, world, sensor):
    d, spot, log = fly(tmp_path, world, sensor=sensor)
    assert spot is None and at_home(d), log


def test_survey_only_returns_home(tmp_path):
    d, spot, log = fly(tmp_path, BIG, cfg=Config(size_x=1.5, size_y=1.5, out=str(tmp_path), land_on_target=False))
    assert at_home(d), log


def test_low_battery_returns_home(tmp_path):
    d, spot, log = fly(tmp_path, [], vbat=3.3)
    assert spot is None and at_home(d) and "Akku" in " ".join(log), log


def test_ctrl_c_lands_in_place(tmp_path):
    fired = []

    def hook(d):
        if d.t > 20 and not fired:
            fired.append(1)
            raise KeyboardInterrupt
    d, spot, log = fly(tmp_path, [], hook)
    assert d.landed_height() == 0 and d.t < 30, log


def test_link_loss_ends_mission(tmp_path):
    def hook(d):
        if d.t > 20:
            raise LinkLost("Test")
    d, spot, log = fly(tmp_path, [], hook)
    assert spot is None and "FUNK" in " ".join(log)
    assert "FUNK" in (tmp_path / "meldungen.txt").read_text()


def test_link_loss_lands_gently_instead_of_dropping(tmp_path):
    def hook(d):
        if d.t > 20:
            raise LinkLost("Test")
    d = SimDrone([])
    wait, stop, heights = d.wait, d.stop, []
    d.wait = lambda: hook(d) or wait()
    d.stop = lambda: heights.append(d.pos[2]) or stop()
    Mission(d, Config(size_x=1.5, size_y=1.5, out=str(tmp_path)), say=lambda *_: None).run()
    assert heights[0] < 0.05, "Motoren dürfen erst am Boden ausgehen"


def test_rejects_too_large_area(tmp_path):
    with pytest.raises(ValueError):
        Mission(SimDrone(), Config(size_x=5, size_y=5, out=str(tmp_path))).run()


def test_default_area_is_40cm_forward_and_left(tmp_path):
    d, spot, log = fly(tmp_path, [], cfg=Config(out=str(tmp_path)))
    data = np.genfromtxt(tmp_path / "modell_messpunkte.csv", delimiter=",", names=True)
    assert at_home(d)
    assert 0.35 < data["x"].max() < 0.5 and 0.35 < data["y"].max() < 0.5
    assert data["x"].min() > -0.1 and data["y"].min() > -0.1


def test_no_takeoff_when_position_drifts_on_ground(tmp_path):
    ok = Sample(0, 0.01, -0.01, 0.02, 0.02, 0, 4.0, False)
    check_still([ok])
    for bad in (ok._replace(x=7.0), ok._replace(y=float("nan"))):
        with pytest.raises(NotReady):
            check_still([ok, bad])
    d = SimDrone()

    def arm():
        raise NotReady("Test")
    d.arm = arm
    log = []
    assert Mission(d, Config(out=str(tmp_path)), say=log.append).run() is None
    assert not d.flying and d.cmd is None and "KEIN START" in " ".join(log)


def test_real_recording_of_15cm_box():
    """Von Hand über einen 15 cm hohen Karton getragen; (von, bis) in s über dem Karton."""
    data = np.genfromtxt(Path(__file__).parent / "handtest" / "karton.csv", delimiter=",", names=True)
    points = np.array(estimate_terrain([Sample(*row) for row in data.tolist()]))
    t, h = points[:, 0] - data["t"][0], points[:, 5]
    for a, b in [(8.2, 9.9), (13.3, 14.9), (20.7, 22.7), (27.4, 29.6), (35.8, 37.0)]:
        assert abs(np.median(h[(t > a) & (t < b)]) - 0.15) < 0.03
    for a, b in [(11, 12.6), (16, 19.8), (24, 26.6), (30.4, 35)]:
        assert abs(np.median(h[(t > a) & (t < b)])) < 0.02


def test_flight_data_is_saved_even_after_abort(tmp_path):
    def hook(d):
        d.flight_vars = ["stabilizer.thrust"]
        d.flight_data = [(1.0, 36000.0), (1.02, 36100.0)]
        if d.t > 10:
            raise LinkLost("Test")
    fly(tmp_path, [], hook)
    thrust = np.genfromtxt(tmp_path / "flugdaten.csv", delimiter=",", skip_header=1)
    assert thrust[1, 1] == 36100
    assert len(np.genfromtxt(tmp_path / "sollwerte.csv", delimiter=",", skip_header=1)) > 50


def test_old_flight_folder_is_kept(tmp_path):
    first = tmp_path / "flug"
    first.mkdir()
    (first / "rohdaten.csv").touch()
    assert unused(str(first)) == f"{first}_2"


@pytest.mark.parametrize("value", [0.027, float("nan")])
def test_covered_sensor_stops_motors_quickly(tmp_path, value):
    """Testflug 1: Der Sensor blieb bei 2,7 cm stehen, der Schub stieg fast aufs Maximum."""
    d = SimDrone()
    d._measure = lambda: value
    log = []
    assert Mission(d, Config(out=str(tmp_path)), say=log.append).run() is None
    assert not d.flying and d.t < 1.3 and "NOTAUS" in " ".join(log)


def test_takeoff_is_vertical_despite_position_offset(tmp_path):
    """Testflug 1: Die Schätzung lag am Boden 4-6 cm daneben, die Drohne flog rückwärts los."""
    d = SimDrone([], drift=0)
    d.err = np.array([0.045, -0.045])
    m = Mission(d, Config(out=str(tmp_path)), say=lambda *_: None)
    track = []
    tick = m.tick
    m.tick = lambda: (tick(), track.append(d.pos[:2].copy()))
    m.takeoff()
    assert np.abs(track).max() < 0.02


def test_locked_drone_is_reported():
    check_can_fly(["Is armed", "Is auto armed", "Can fly", "Finished HL trajectory"])
    for states in (["Is auto armed", "Is locked"], ["Is armed"], []):
        with pytest.raises(NotReady):
            check_can_fly(states)


BOX = [(0.17, 0.53, 0.22, 0.48, 0.15)]
SMALL = dict(size_x=0.7, size_y=0.7, max_obstacle=0.15, land_on_target=False)


def test_hold_height_reduces_climb_over_box(tmp_path):
    peak = {}
    for hold in (False, True):
        peak[hold] = []
        for seed in range(4):
            d, _, log = fly(tmp_path, BOX, seed=seed, sensor="peak",
                            cfg=Config(out=str(tmp_path), hold_height=hold, **SMALL))
            assert at_home(d) and not d.frozen, log
            peak[hold].append(d.max_height)
    assert np.mean(peak[False]) > 0.62 and np.mean(peak[True]) < 0.58, peak


@pytest.mark.parametrize("event", ["ctrl_c", "link"])
def test_height_control_is_restored_after_abort(tmp_path, event):
    def hook(d):
        if d.frozen and not hasattr(d, "fired"):
            d.fired = True
            raise KeyboardInterrupt if event == "ctrl_c" else LinkLost("Test")
    d, _, log = fly(tmp_path, BOX, hook, cfg=Config(out=str(tmp_path), hold_height=True, **SMALL))
    assert d.fired and not d.frozen


def test_freeze_ends_by_itself(tmp_path):
    d = SimDrone(BOX)
    m = Mission(d, Config(out=str(tmp_path), hold_height=True, **SMALL), say=lambda *_: None)
    m.takeoff()
    m._freeze(True)
    m.hold(3.6)
    assert not d.frozen and not m.frozen


@pytest.mark.parametrize("sensor", ["peak", "blend"])
def test_lands_on_carton_with_hold_height(tmp_path, sensor):
    carton = [(0.52, 0.875, 0.17, 0.435, 0.15)]
    d, spot, log = fly(tmp_path, carton, seed=2, sensor=sensor,
                       cfg=Config(out=str(tmp_path), hold_height=True, size_x=1.2, size_y=0.8,
                                  max_obstacle=0.15, spacing=0.10))
    assert spot is not None and d.landed_height() == 0.15 and not d.crashed, log


def test_height_returns_gently_after_frozen_line(tmp_path):
    """Nach dem Einfrieren darf die Sollhöhe nicht springen."""
    d = SimDrone([])
    m = Mission(d, Config(out=str(tmp_path), hold_height=True, **SMALL), say=lambda *_: None)
    m.takeoff()
    m._freeze(True)
    d.pos[2] += 0.2          # auf der Bahn 20 cm gestiegen
    m.hold(1.0)
    before = m.last.range
    m._freeze(False)
    n = len(m.setpoints)
    m.hold(3.0)
    z = np.array([row[3] for row in m.setpoints[n:]])
    assert abs(z[0] - before) < 0.05 and np.abs(np.diff(z)).max() < 0.01
    assert z[-1] == pytest.approx(m.cfg.height) and not m.returning


def test_picks_highest_of_the_wide_enough_low_objects(tmp_path):
    world = [(0.30, 0.60, 0.10, 0.38, 0.05),    # breit, aber niedriger
             (0.78, 1.08, 0.40, 0.70, 0.09),    # höchste breite Fläche
             (0.30, 0.38, 0.60, 0.68, 0.10)]    # am höchsten, aber zu klein
    cfg = Config(out=str(tmp_path), hold_height=True, size_x=1.2, size_y=0.8,
                 max_obstacle=0.15, spacing=0.10, min_height=0.05)
    d, spot, log = fly(tmp_path, world, seed=1, sensor="peak", cfg=cfg)
    assert d.landed_height() == 0.09, log
    big = [o for o in np.loadtxt(tmp_path / "modell_objekte.csv", delimiter=",", skiprows=1)
           if min(o[2], o[3]) > 0.18]
    assert len(big) == 2 and big[0][4] == pytest.approx(0.09, abs=0.035)  # einzelne Ausreißer bis ca. 3 cm


@pytest.mark.parametrize("remeasure", [False, True])
def test_lands_on_turned_carton_next_to_tall_narrow_object(tmp_path, remeasure):
    world = [(0.20, 0.30, 0.45, 0.55, 0.21), (0.55, 0.905, 0.25, 0.515, 0.15, 35)]
    cfg = Config(out=str(tmp_path), hold_height=True, size_x=1.2, size_y=0.8, max_obstacle=0.25,
                 spacing=0.10, min_height=0.05, remeasure=remeasure)
    d, spot, log = fly(tmp_path, world, seed=3, sensor="peak", cfg=cfg)
    assert d.landed_height() == 0.15, log


def test_narrow_objects_are_listed_but_empty_floor_stays_empty(tmp_path):
    world = [(0.20, 0.30, 0.45, 0.55, 0.21), (0.55, 0.905, 0.10, 0.365, 0.15)]
    for objects, expected in ((world, 1), ([], 0)):
        cfg = Config(out=str(tmp_path), hold_height=True, size_x=1.2, size_y=0.8, spacing=0.10,
                     max_obstacle=0.25, min_height=0.05, land_on_target=False)
        m = Mission(SimDrone(objects, seed=2, sensor="blend"), cfg, say=lambda *_: None)
        m.run()
        narrow = [o for o in m.objects if o.schmal == 1]
        assert len(narrow) == expected, m.objects
        if narrow:
            assert np.hypot(narrow[0].x - 0.25, narrow[0].y - 0.50) < 0.08


def test_box_view_finds_rotated_box():
    """Boxen-Ansicht: Maße und Drehung stimmen, schmale Objekte bleiben kleine Quader."""
    from types import SimpleNamespace
    from ansicht3d import NARROW, boxes
    from objekte import Objekt
    angle, pts = np.radians(30), []
    for x in np.arange(0, 1.2, 0.02):
        for y in np.arange(0, 1.2, 0.02):
            u = (x - .6) * np.cos(angle) + (y - .6) * np.sin(angle)
            v = (y - .6) * np.cos(angle) - (x - .6) * np.sin(angle)
            pts.append(SimpleNamespace(x=x, y=y, h=.15 if abs(u) < .18 and abs(v) < .13 else 0.))
    wide, narrow = boxes(pts, [Objekt(.6, .6, .4, .4, .15), Objekt(.2, .2, 0, 0, .05, 1)])
    assert np.hypot(wide[0] - .6, wide[1] - .6) < .02
    assert sorted(wide[3:5]) == pytest.approx([.26, .36], abs=.04)
    assert wide[5] == .15
    assert narrow[3:5] == [NARROW, NARROW]


def test_position_guard_still_notices_a_runaway(tmp_path):
    """Nachlauf ist erlaubt, echtes Wegziehen nicht."""
    def hook(d):
        if d.t > 12:
            d.pos[1] += 0.06        # schneller weg, als sie gegenhalten kann (1,2 m/s)
    d, spot, log = fly(tmp_path, [], lambda d: hook(d), cfg=Config(
        out=str(tmp_path), hold_height=True, **SMALL))
    assert "Position weicht" in " ".join(log)


@pytest.mark.parametrize("turn", [True, False])
def test_turn_flies_nose_first(tmp_path, turn):
    """Mit turn zeigt die Nase auf jeder Bahn in Flugrichtung, ohne bleibt sie vorne."""
    seen = []

    def hook(d):
        speed = np.hypot(*d.vel)
        if d.frozen and speed > 0.3:
            way = np.degrees(np.arctan2(d.vel[1], d.vel[0]))
            seen.append((abs((d.yaw - way + 180) % 360 - 180), abs(d.yaw)))
    d, spot, log = fly(tmp_path, [], hook, cfg=Config(
        out=str(tmp_path), hold_height=True, turn=turn, **SMALL))
    off, yaw = np.array(seen).T
    assert not d.crashed and len(seen) > 20
    if turn:
        assert off.max() < 15 and yaw.max() > 170
    else:
        assert yaw.max() < 1


def test_shift_follows_clear_evidence():
    """Wie in show_final: 17 cm gewandert, die Überflüge streifen das Objekt nur."""
    import rechteck
    rect = rechteck.Rechteck(.75, .65, np.radians(37), .18, .135, .15, .02, 0.)
    true = np.array([.10, -.14])
    t = np.linspace(-.5, .5, 200)
    xy = np.r_[np.c_[np.full(200, .75), .65 + t], np.c_[.75 + t, np.full(200, .65)]]
    moved = [rect.x + true[0], rect.y + true[1], *rect[2:7]]
    h = rechteck._model(xy[:, 0], xy[:, 1], moved)
    h += np.random.default_rng(0).normal(0, .004, len(h))
    found, error = rechteck.shift(rect, np.c_[xy, h])
    assert np.hypot(*(found - true)) < .05
    assert error < .02


@pytest.mark.parametrize("sway, ok", [(0.065, True), (0.16, False)])
def test_steady_accepts_normal_sway(tmp_path, sway, ok):
    """Wie in show_final_2: normales Pendeln darf die Landung nicht verhindern."""
    m = Mission(SimDrone([]), Config(out=str(tmp_path)), say=lambda _: None)
    m.cmd = np.array([.6, .6, .6])
    k = [0]

    def tick():
        for _ in range(5):
            k[0] += 1
            phase = k[0] * 2 * np.pi / 150
            m.last = Sample(k[0] / 100, .6 + sway * np.cos(phase), .6 + sway * np.sin(phase),
                            .6, .6, 0., 4., False)
            m.samples.append(m.last)
    m.tick = tick
    assert m._steady() is ok


def test_offset_moves_landing_point(tmp_path):
    from sim import SimDrone as Sim
    ends = []
    for offset in ((0., 0.), (.03, -.02)):
        box = (.3, .7, .3, .7, .15)
        d = Sim([box], seed=3, sensor="blend")
        m = Mission(d, Config(size_x=1., size_y=1., max_obstacle=.25, hold_height=True, spacing=.1,
                              min_height=.05, remeasure=True, offset=offset, out=str(tmp_path)),
                    say=lambda _: None)
        spot = m.run()
        assert spot is not None and d.landed_height() == .15
        ends.append((spot.x, spot.y))
    assert np.subtract(*ends[::-1]) == pytest.approx([.03, -.02], abs=.005)
