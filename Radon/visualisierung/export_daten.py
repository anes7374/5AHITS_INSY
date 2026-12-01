"""
export_daten.py -- schreibt alle Ergebnisse in die HTML-Seite (Phase 7).

    vorlage.html  +  ../design/bericht.css  +  ergebnisse/*.json  +  Testergebnis   ->   index.html

Ausführen (im Ordner Radon/, nach `py -3.14 analyse.py`):
    py -3.14 visualisierung/export_daten.py

Warum eine einzige Datei mit eingebettetem JSON (wie im NN-Projekt, E-23 dort): Per Doppelklick
geöffnete Seiten (file://) dürfen keine Nachbardateien per fetch laden. So läuft die Seite
offline, per Doppelklick und auf GitHub Pages gleich.

Zusätzlich läuft pytest einmal mit; die Zahl der bestandenen Tests steht im Kapitel "Methodik"
(R-03: keine Zahl auf der Seite ist von Hand eingetippt).
"""

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HIER = Path(__file__).resolve().parent
PROJEKT = HIER.parent
sys.path.insert(0, str(PROJEKT))          # damit "radon" ohne Installation importierbar ist

from radon import konfig as K             # noqa: E402  (nach dem sys.path-Eintrag)

PLATZHALTER = "/*__DATEN__*/null"
# Gemeinsames Design-System aller INSY-Seiten (design/DESIGN-SYSTEM.md); wird eingebettet, damit
# die Seite eine einzige Datei bleibt (file:// darf keine Nachbardateien per fetch laden).
DESIGN = PROJEKT.parent / "design" / "bericht.css"
CSS_PLATZHALTER = "/*__BERICHT_CSS__*/"
KAPITEL = ["daten", "kennzahlen", "verlauf", "rhythmus", "haus", "urlaub", "wetter",
           "gesundheit", "zukunft"]


def testergebnis() -> dict:
    """Führt pytest aus und liest "N passed" / "M failed" aus der letzten Zeile.

    Rückgabe: {"bestanden": N, "fehlgeschlagen": M, "zeile": letzte Ausgabezeile}.
    Seiteneffekt: startet einen Python-Prozess (~2 s).
    """
    lauf = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=PROJEKT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    zeile = (lauf.stdout.strip().splitlines() or [""])[-1]
    zahl = lambda wort: int(m.group(1)) if (m := re.search(rf"(\d+) {wort}", zeile)) else 0
    return {"bestanden": zahl("passed"), "fehlgeschlagen": zahl("failed"), "zeile": zeile}


def main() -> None:
    daten = {n: json.loads((K.ERGEBNISSE / f"{n}.json").read_text(encoding="utf-8"))
             for n in KAPITEL}
    daten["raeume"] = [{"id": r, "name": v["name"]} for r, v in K.RAEUME.items()]
    daten["tests"] = testergebnis()
    daten["erzeugt"] = datetime.now().strftime("%d.%m.%Y %H:%M")

    vorlage = (HIER / "vorlage.html").read_text(encoding="utf-8")
    if PLATZHALTER not in vorlage:
        raise SystemExit(f"Platzhalter {PLATZHALTER} fehlt in vorlage.html")
    # WICHTIG: "</" im JSON escapen, sonst beendet ein "</script>" in einem Text das Skript.
    json_text = json.dumps(daten, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    if CSS_PLATZHALTER not in vorlage:
        raise SystemExit(f"Platzhalter {CSS_PLATZHALTER} fehlt in vorlage.html")
    seite = vorlage.replace(CSS_PLATZHALTER, DESIGN.read_text(encoding="utf-8")).replace(PLATZHALTER, json_text)
    ziel = HIER / "index.html"
    ziel.write_text(seite, encoding="utf-8")
    print(f"{ziel.relative_to(PROJEKT)}: {ziel.stat().st_size / 1024:.0f} KB, "
          f"Tests: {daten['tests']['zeile']}")


if __name__ == "__main__":
    main()
