"""
bereinigung.py -- Messfehler entfernen und auf Stunden/Tage verdichten (Phase 1).

Regeln (Begründung und Messung: E-05 in CLAUDE.md):

  R1  Anlaufphase: Nach jedem Neustart (Betriebszeit springt zurück) baut sich der Messwert erst
      auf, der Sensor mittelt über etwa eine Stunde. Werte mit Betriebszeit < 60 min fallen weg.
  R2  Nullen bleiben! Bei laufendem Sensor bedeutet 0 "unter der Anzeigeschwelle" (z. B.
      Technikraum Anfang April, Umgebung ≈ 5-10 Bq/m³). Sie zu verwerfen würde jedes Mittel nach
      oben verzerren. Nur "-0.0" (Schlafzimmer-Gerät) wird zu 0.0 vereinheitlicht.
  R3  Lücken werden NICHT aufgefüllt: Eine Stunde ohne Meldung bleibt NaN. Interpolation würde
      genau dort Werte erfinden, wo z. B. ein Neustart oder Stromausfall war.

Verdichtung: Rohmeldungen kommen etwa alle 5-10 min. Für fast alle Analysen reicht das
Stundenmittel; Tagesmittel nur, wenn genug Stunden des Tages gemessen sind.

Verwendung:
    from radon.bereinigung import bereinige_alle, stundentabelle, tagesmittel
"""

import pandas as pd

from . import konfig as K


def finde_neustarts(betriebszeit: pd.Series) -> pd.Series:
    """Markiert die Meldungen, mit denen ein Sensor (neu) zu zählen beginnt.

    Parameter:
        betriebszeit: Series in Minuten, zeitlich sortiert (eine Zeile je Meldung eines Geräts).

    Rückgabe:
        bool-Series gleicher Länge: True an der ersten Meldung nach jedem Neustart.
        Die allererste Meldung zählt nicht als Neustart (davor gibt es keinen Vergleich).

    Kriterium: Die Betriebszeit fällt um mehr als NEUSTART_SPRUNG_MIN (100 min) gegenüber der
    vorigen Meldung. Kleine Rücksprünge (z. B. 185 -> 180) gibt es, wenn zwei Meldekanäle
    desselben Geräts leicht versetzt eintreffen -- das ist kein Neustart.
    """
    return betriebszeit.diff() < -K.NEUSTART_SPRUNG_MIN


def bereinige_radon(t: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Wendet R1 und R2 auf die Meldungen eines Radon-Sensors an.

    Parameter:
        t: DataFrame[radon (Bq/m³), betriebszeit (min, NaN wenn das Gerät keine meldet)],
           UTC-Index, wie aus laden.teile_auf().

    Rückgabe:
        (serie, bericht)
        serie:   bereinigte Radonwerte in Bq/m³, UTC-Index (nur gültige Meldungen)
        bericht: dict mit Zählungen und Zeitpunkten für das Kapitel "Daten & Qualität":
                 n_roh, n_anlauf (durch R1 entfernt), n_null (behaltene Nullen), n_gueltig,
                 neustarts (Liste ISO-Zeitpunkte), luecken (Liste [start, ende, stunden] > 1 h),
                 erste, letzte (ISO).
    """
    radon = t["radon"].copy()
    radon[radon == 0] = 0.0                        # R2: "-0.0" -> 0.0 (−0.0 == 0 ist True)

    bz = t["betriebszeit"]
    hat_bz = bz.notna().any()
    if hat_bz:
        neustart = finde_neustarts(bz)
        anlauf = bz < K.ANLAUF_MIN                 # R1
    else:                                          # Schlafzimmer: keine Betriebszeit bekannt
        neustart = pd.Series(False, index=t.index)
        anlauf = pd.Series(False, index=t.index)

    gueltig = radon[~anlauf]

    # Lücken: Abstand zwischen zwei gültigen Meldungen > 1 h (normal sind 5-10 min)
    abst = gueltig.index.to_series().diff()
    gross = abst[abst > pd.Timedelta(hours=1)]
    luecken = [[(e - d).isoformat(), e.isoformat(), round(d.total_seconds() / 3600, 1)]
               for e, d in gross.items()]

    bericht = {
        "n_roh": int(len(radon)),
        "n_anlauf": int(anlauf.sum()),
        "n_null": int((gueltig == 0).sum()),
        "n_gueltig": int(len(gueltig)),
        "neustarts": [z.isoformat() for z in t.index[neustart.to_numpy()]],
        "hat_betriebszeit": bool(hat_bz),
        "luecken": luecken,
        "erste": gueltig.index[0].isoformat(),
        "letzte": gueltig.index[-1].isoformat(),
    }
    return gueltig, bericht


def bereinige_alle(geraete: dict) -> tuple[dict, dict]:
    """Bereinigt alle Radonsensoren.

    Parameter:
        geraete: Ergebnis von laden.teile_auf().

    Rückgabe:
        (radon, berichte) -- radon = {raum_id: bereinigte Series}, berichte = {raum_id: bericht}.
    Klima- und Wetterdaten brauchen keine Bereinigung (geprüft: CO₂ 313-1778 ppm, Temperaturen,
    Druck und Wind ohne Ausreißer, siehe E-05); sie werden unverändert weitergereicht.
    """
    radon, berichte = {}, {}
    for rid, t in geraete["radon"].items():
        radon[rid], berichte[rid] = bereinige_radon(t)
    return radon, berichte


def stundentabelle(radon: dict, geraete: dict) -> pd.DataFrame:
    """Baut die zentrale Stundentabelle für alle Analysen.

    Parameter:
        radon:   {raum_id: bereinigte Series} aus bereinige_alle()
        geraete: Ergebnis von laden.teile_auf() (für Klima und Wetter)

    Rückgabe:
        DataFrame mit lückenlosem UTC-Stundenraster vom ersten bis zum letzten Messzeitpunkt.
        Spalten: <raum_id> (Radon-Stundenmittel, Bq/m³) für jeden Raum,
                 <klima_raum>_<größe> (z. B. kueche_co2, schlafzimmer_temp),
                 w_<größe> (Wetter, z. B. w_t2m).
        Stunden ohne Meldung sind NaN (R3).

    WICHTIG: resample("1h") auf UTC -- die Stunde 10:00 enthält Meldungen von 10:00:00 bis
    10:59:59. Ein Stundenwert steht also für die Stunde, die zu diesem Zeitpunkt *beginnt*.
    """
    teile = {rid: s.resample("1h").mean() for rid, s in radon.items()}
    for rid, t in geraete["klima"].items():
        for groesse, s in t.items():
            teile[f"{rid}_{groesse}"] = s.resample("1h").mean()
    for groesse, s in geraete["wetter"].items():
        teile[f"w_{groesse}"] = s.resample("1h").mean()
    tab = pd.DataFrame(teile)
    raster = pd.date_range(tab.index.min(), tab.index.max(), freq="1h", tz="UTC")
    return tab.reindex(raster).rename_axis("zeit_utc")


def tagesmittel(stunden: pd.DataFrame, min_stunden: int = 18) -> pd.DataFrame:
    """Tagesmittel nach Ortszeit (Kalendertag in Wien).

    Parameter:
        stunden:     Stundentabelle aus stundentabelle()
        min_stunden: ein Tagesmittel wird nur gebildet, wenn so viele Stunden des Tages einen
                     Wert haben; sonst NaN. 18 von 24 = drei Viertel des Tages -- ein Tag mit
                     nur Nachtstunden wäre wegen des Tagesgangs (Maximum 6 Uhr) zu hoch.

    Rückgabe:
        DataFrame, Index = Datum (tz-aware, Mitternacht Wien), gleiche Spalten wie `stunden`.
    """
    lokal = stunden.tz_convert(K.ZEITZONE)
    mittel = lokal.resample("D").mean()
    anzahl = lokal.resample("D").count()
    return mittel.where(anzahl >= min_stunden)


def ortszeit(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC-Index -> Wiener Ortszeit (für Uhrzeit des Tages und Wochentag)."""
    return index.tz_convert(K.ZEITZONE)


def anteil_gemessen(stunden: pd.DataFrame, spalten: list[str]) -> dict:
    """Anteil der Stunden mit Wert je Spalte, gezählt ab der ersten Messung dieser Spalte.

    Rückgabe: {spalte: Anteil 0..1}. Für das Kapitel "Daten & Qualität".
    """
    erg = {}
    for sp in spalten:
        s = stunden[sp]
        ab = s.first_valid_index()
        erg[sp] = float(s.loc[ab:].notna().mean()) if ab is not None else 0.0
    return erg


__all__ = [
    "finde_neustarts", "bereinige_radon", "bereinige_alle", "stundentabelle",
    "tagesmittel", "ortszeit", "anteil_gemessen",
]
