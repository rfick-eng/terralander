# TerraLander

**Autonome Geländevermessung und Landeplatzsuche mit einer Mini-Drohne**

*Autonomous terrain mapping and landing site selection with a 30 g Crazyflie drone, using only onboard
sensors. No GPS, no external tracking.*

Die Idee dahinter: Wer an einem unbekannten Ort landen will, muss ihn erst vermessen und dann die
passende Fläche auswählen. TerraLander löst dieses Landeproblem im Kleinen.

Eine 30 g schwere Drohne (Bitcraze Crazyflie mit Flow-Deck v2) fliegt einen unbekannten Bereich in
Bahnen ab, baut aus einem nach unten gerichteten Abstandssensor ein Höhenmodell, findet darin die Objekte, wählt
die höchste ausreichend große Fläche und landet dort. Ohne GPS und ohne externes Tracking: Ihre
Position schätzt sie mit dem optischen Flusssensor des Flow-Decks und der Trägheitssensorik.

Entstanden bei einem Drohnen-Hackathon eines Universitätslehrstuhls.

![Höhenmodell links, erkannte Objekte als Hitboxen rechts](bilder/3d_ansicht.png)

Der finale Flug zum Drehen, Zoomen und Abspielen: [`final/modell_3d.html`](final/modell_3d.html)
herunterladen und im Browser öffnen. Alle Flüge, auch die misslungenen, stehen im [Fluglog](FLUGLOG.md).

## Ablauf

1. **Abheben** und den Schwebeschub messen.
2. **Scannen** in parallelen Bahnen, z. B. 14 Bahnen auf 120 × 120 cm.
3. **Höhenmodell** berechnen, Objekte finden und vermessen.
4. **Landeplatz wählen:** die höchste Fläche, die breit genug ist.
5. **Nachmessen** (`--remeasure`): Ziel zweimal kreuzweise überfliegen und ausgleichen, wie weit die
   Positionsschätzung seit dem Scan gewandert ist.
6. **Landen** und 3D-Ansicht speichern.

## Was daran schwierig war

| Problem | Lösung |
|---|---|
| Die Firmware hält den Abstand nach unten konstant. Über einem Karton steigt die Drohne deshalb mit, und der Karton ist in den Daten kaum zu sehen. | Auf den Bahnen ist der Höhenregler eingefroren. Das Programm führt den Schub selbst sanft nach und rechnet Objekte dabei heraus (`hoehe.py`). |
| Flughöhe und Geländehöhe sind nicht getrennt messbar. | Beide werden nach dem Scan gemeinsam aus Abstand und Beschleunigung geschätzt (`terrain.py`). |
| Der Messfleck ist am Boden rund 17 cm breit und verwischt Kanten. | Ein Rechteck mit weichem Rand wird an die Messwerte angepasst: Mitte, Drehung, Größe (`rechteck.py`). |
| Die Positionsschätzung wandert im Flug um mehrere cm. | Das Rechteck wird vor der Landung in frischen Messwerten wiedergesucht, bei großer Abweichung zweimal. |

## Ergebnisse

Echte Flüge mit einem Karton von 35,5 × 26,5 × 15 cm:

| | |
|---|---|
| Gemessene Höhe (9 Flüge ohne `--turn`) | 14,6 bis 15,9 cm |
| Gemessene Grundfläche aus dem Raster | 30–40 × 20–45 cm, also nur grob |
| Landungen auf dem Karton, ohne `--turn` | 4 von 8 zu Ende geflogenen Versuchen, darunter der finale Flug. Die Landung wurde zwischendurch mehrfach verbessert, Einzelheiten im [Fluglog](FLUGLOG.md). |
| Flugdauer des finalen Flugs (14 Bahnen, mit Nachmessen) | 81 s |

In der Simulation (120 × 120 cm) landete die Drohne mit Nachmessen in 26 von 26 Flügen auf dem Karton.

**Grenzen:** Von schmalen Objekten (unter ca. 20 cm) sind nur die Position und eine Mindesthöhe
bekannt. Sehr flache Objekte können fehlen, und schwache Spuren sind manchmal Fehlalarme. Sie sind als
„unsicher“ markiert. In früheren Testflügen rutschte die Drohne auch von der Kante oder stürzte ab.

## Hardware und Installation

Crazyflie 2.x, Flow-Deck v2, Crazyradio. Python 3 unter Linux.

```bash
uv venv && uv pip install -r requirements.txt
source .venv/bin/activate
python main.py sim             # ohne Hardware
python main.py check           # Sensoren prüfen, Motoren bleiben aus
python main.py survey          # nur scannen, Landung am Start
python main.py fly             # scannen und auf der besten Fläche landen
```

Der vollständige Flug, hier über 120 × 120 cm:

```bash
python main.py fly --size 1.2 1.2 --spacing 0.094 --max-obstacle 0.25 --hold-height --remeasure --out show
```

| Option | Bedeutung |
|---|---|
| `--size VORNE LINKS` | Bereich in m |
| `--max-obstacle` | höchstes Objekt in m, bestimmt die Flughöhe |
| `--spacing` | Abstand der Bahnen in m |
| `--hold-height` | Höhenregler auf den Bahnen einfrieren |
| `--remeasure` | Ziel vor der Landung nachmessen |
| `--offset VOR LINKS` | Landepunkt mit `--remeasure` um ein paar cm verschieben, in m |
| `--turn` | am Bahnende umdrehen und immer mit der Nase voraus fliegen (Experiment, **nicht empfohlen**: Im echten Flug driftete die Drohne dabei stark ab, ohne es zu merken) |
| `--min-height` | flachere Flächen zählen als Boden (Standard 5 cm) |
| `--uri` | Adresse der Drohne |

## Aufbau und Sicherheit

- Die Drohne startet in der **hinteren rechten Ecke** und fliegt nach vorne (+x) und links (+y).
  Rundum etwa 50 cm Platz lassen, Zuschauer auf Abstand.
- Gemusterter, gut beleuchteter Boden. Die **Bahnenden müssen freier Boden** sein.
- Die Drohne fliegt 35 cm über `--max-obstacle` und sieht nur nach unten: **Höhere Objekte rammt sie.**
- Mindestens 15 cm Platz zwischen den Objekten.
- Akku möglichst voll (ab 4,1 V). Unter 3,2 V im Flug bricht sie ab und kehrt zum Start zurück.
- **Strg+C** landet an Ort und Stelle, **ein zweites Strg+C** schaltet die Motoren ab.

## Ausgabe

Jeder Flug bekommt einen eigenen Ordner:

- `modell_3d.html`: drehbare 3D-Ansicht, Gelände und Hitboxen nebeneinander, mit abspielbarem Flug
- `modell.png`, `modell.obj`, `modell.npz`: Karte, 3D-Modell, Raster
- `modell_objekte.csv`, `modell_messpunkte.csv`: Objekte und Geländepunkte
- `rohdaten.csv`, `sollwerte.csv`, `flugdaten.csv`, `meldungen.txt`: Flugdaten, auch nach einem Abbruch

## Dateien

| Datei | Aufgabe |
|---|---|
| `main.py` | Startprogramm und Optionen |
| `mission.py` | Flugablauf und Abbruchregeln |
| `drone.py`, `sim.py` | echte Crazyflie und Simulation mit derselben Schnittstelle |
| `terrain.py`, `hoehe.py` | Geländehöhe nach dem Scan und Flughöhe im Flug |
| `heightmap.py`, `objekte.py`, `rechteck.py` | Höhenkarte, Objekterkennung, Vermessung |
| `ansicht3d.py`, `ansicht3d.html`, `karte.py` | 3D-Ansicht, Karten neu zeichnen |
| `handtest.py` | Sensortest von Hand, Motoren aus |
| `test_mission.py` | Tests: `python -m pytest -q` |
