"""
laden.py -- CSV einlesen und nach Geräten aufteilen (Phase 1).

Aufbau der Rohdatei (siehe E-01 in CLAUDE.md): Jede Zeile ist **eine** Meldung **eines** Geräts,
alle anderen Spalten der Zeile sind leer. Die Datei ist also eine lange Tabelle, die nur breit
aussieht. Für die Auswertung wird sie in eine Tabelle pro Gerät zerlegt -- jede mit eigenem,
sortiertem UTC-Zeitindex und nur ihren eigenen Spalten.

Verwendung:
    from radon.laden import lade_rohdaten, teile_auf
    roh = lade_rohdaten()
    geraete = teile_auf(roh)          # {"radon": {...}, "klima": {...}, "wetter": DataFrame}
"""

from pathlib import Path

import pandas as pd

from . import konfig as K


def lade_rohdaten(pfad: Path = K.ROHDATEN) -> pd.DataFrame:
    """Liest die CSV und setzt einen UTC-Zeitindex.

    Parameter:
        pfad: CSV-Datei (Standard: daten/radon_sample_data.csv).

    Rückgabe:
        DataFrame mit allen Originalspalten außer den beiden Zeitspalten; Index = Zeitpunkt der
        Meldung als tz-aware UTC-Timestamp, aufsteigend sortiert. ~229 000 Zeilen.

    WICHTIG: Die Spalte "Zeit (Europe/Vienna)" wird bewusst NICHT verwendet: Sie hat keine
    Zeitzonenangabe, und in der Nacht der Zeitumstellung wäre eine Stunde doppelt. Die UTC-Spalte
    ist eindeutig; Ortszeit wird bei Bedarf daraus berechnet.
    """
    df = pd.read_csv(pfad, encoding="utf-8")
    # ISO-8601 mit 'Z' und Mikrosekunden, z. B. 2026-03-24T19:37:54.005088Z
    zeit = pd.to_datetime(df["Zeit (UTC)"], format="ISO8601", utc=True)
    df = df.drop(columns=["Zeit (UTC)", "Zeit (Europe/Vienna)"])
    df.index = pd.DatetimeIndex(zeit, name="zeit_utc")
    return df.sort_index()


def _spalte(praefix: str, suffix: str) -> str:
    """Baut einen CSV-Spaltennamen "<Präfix> – <Suffix>" (mit Halbgeviertstrich, siehe konfig)."""
    return f"{praefix}{K.TRENNER}{suffix}"


def teile_auf(roh: pd.DataFrame) -> dict:
    """Zerlegt die Rohtabelle in eine Tabelle pro Gerät.

    Parameter:
        roh: Ergebnis von lade_rohdaten().

    Rückgabe: dict mit
        "radon":  {raum_id: DataFrame[radon, betriebszeit]} -- betriebszeit ist NaN beim
                  Schlafzimmer, dessen Gerät keine Betriebszeit meldet.
        "klima":  {raum_id: DataFrame[co2, temp, druck, feuchte]}
        "wetter": DataFrame[t2m, druck, wind, boden0, boden6, boden54]
    Jede Tabelle enthält nur Zeilen, in denen ihr Gerät tatsächlich gemeldet hat
    (Kriterium: Hauptspalte nicht leer). Index bleibt UTC.

    Keine Werte werden verändert -- Bereinigung ist Aufgabe von bereinigung.py.
    """
    radon = {}
    for rid, info in K.RAEUME.items():
        sp_r = _spalte(info["csv"], K.SP_RADON)
        sp_b = _spalte(info["csv"], K.SP_BETRIEB)
        zeilen = roh[sp_r].notna()
        t = pd.DataFrame({"radon": roh.loc[zeilen, sp_r]})
        # Schlafzimmer: anderes Gerät, meldet keine Betriebszeit -> Spalte fehlt in der CSV
        t["betriebszeit"] = roh.loc[zeilen, sp_b] if sp_b in roh.columns else float("nan")
        radon[rid] = t

    klima = {}
    for rid, praefix in K.KLIMA.items():
        spalten = {k: _spalte(praefix, v) for k, v in K.SP_KLIMA.items()}
        # Hauptspalte CO2: Feuchte gibt es erst ab 10.07., die anderen Größen von Anfang an.
        zeilen = roh[spalten["co2"]].notna()
        klima[rid] = pd.DataFrame({k: roh.loc[zeilen, v] for k, v in spalten.items()})

    sp_w = {k: _spalte("Wetter", v) for k, v in K.SP_WETTER.items()}
    zeilen = roh[sp_w["t2m"]].notna()
    wetter = pd.DataFrame({k: roh.loc[zeilen, v] for k, v in sp_w.items()})

    return {"radon": radon, "klima": klima, "wetter": wetter}
