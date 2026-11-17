"""
wetter.py -- Wetterhistorie für Mining von Open-Meteo laden und cachen (Phase 2).

Wozu: Die Messung deckt nur März-Oktober ab, der Winter fehlt. Für die Winterprognose braucht das
Modell das Wetter, wie es im Winter in Mining typischerweise ist -- dafür 10 Jahre Stundenwerte.

Zwei Quellen (beide kostenlos, ohne Schlüssel, https://open-meteo.com):
  archiv      ERA5-Reanalyse, archive-api.open-meteo.com, ab 2016. Lang und gleichmäßig, aber
              Bodentemperaturen nur in Schichten (0-7 cm, 28-100 cm).
  vergleich   "Historical Forecast", historical-forecast-api.open-meteo.com, nur für den
              Messzeitraum. Hat dieselben Bodentiefen wie die CSV (0/6/54 cm) -- damit wird
              geprüft, ob die Wetterspalten der CSV von Open-Meteo stammen und zum Ort passen.

Beide Antworten werden als CSV in daten/ gespeichert; ist die Datei da, wird nicht neu geladen
(reproduzierbar, offline, schont den Dienst). Neu laden: Datei löschen.

Standort: Gemeindezentrum Mining (öffentliche Geografie, nicht das Haus), siehe E-07.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from . import konfig as K

# Gemeindezentrum Mining (Bezirk Braunau am Inn), ~340 m Seehöhe. Das Rechenraster von ERA5 ist
# ~25 km, das der Vorhersagemodelle 2-11 km -- genauer als auf 2 Stellen braucht es nicht.
BREITE = 48.28
LAENGE = 13.17

ARCHIV_DATEI = K.DATEN / "wetter_mining_era5.csv"
VERGLEICH_DATEI = K.DATEN / "wetter_mining_vergleich.csv"

# Open-Meteo-Variable -> Spaltenname im Projekt (gleiche Namen wie die Wetterspalten der
# Stundentabelle ohne "w_", siehe konfig.SP_WETTER)
ARCHIV_VARIABLEN = {
    "temperature_2m": "t2m",
    "surface_pressure": "druck",        # Stationsdruck, nicht auf Meereshöhe -> wie CSV (~978 hPa)
    "wind_speed_10m": "wind",
    "soil_temperature_0_to_7cm": "boden0_7",
    "soil_temperature_28_to_100cm": "boden28_100",
}
VERGLEICH_VARIABLEN = {
    "temperature_2m": "t2m",
    "surface_pressure": "druck",
    "wind_speed_10m": "wind",
    "soil_temperature_0cm": "boden0",
    "soil_temperature_6cm": "boden6",
    "soil_temperature_54cm": "boden54",
}


def _hole(url: str, parameter: dict, variablen: dict) -> pd.DataFrame:
    """Ruft die Open-Meteo-API auf und macht aus der Antwort einen DataFrame.

    Parameter:
        url:       Endpunkt
        parameter: Abfrageparameter ohne "hourly" (Ort, Zeitraum)
        variablen: {open_meteo_name: spaltenname}

    Rückgabe: DataFrame, Index = UTC-Stunde, Spalten = Projektnamen.
    Seiteneffekt: eine HTTP-Anfrage. Wirft bei HTTP-Fehlern eine Ausnahme (kein stilles Weiterrechnen
    ohne Wetterdaten).
    """
    q = dict(parameter, hourly=",".join(variablen), timezone="GMT", wind_speed_unit="kmh")
    voll = url + "?" + urllib.parse.urlencode(q)
    # Allgemeiner Client-Name, keine persönlichen Angaben in der Anfrage.
    anfrage = urllib.request.Request(voll, headers={"User-Agent": "radon-schulprojekt/1.0"})
    with urllib.request.urlopen(anfrage, timeout=120) as antwort:
        daten = json.load(antwort)
    h = daten["hourly"]
    zeit = pd.to_datetime(h["time"], utc=True)
    return pd.DataFrame({neu: h[alt] for alt, neu in variablen.items()},
                        index=pd.DatetimeIndex(zeit, name="zeit_utc"))


def _cache(datei: Path, lade) -> pd.DataFrame:
    """Liest `datei`, oder ruft `lade()` auf und speichert das Ergebnis dort."""
    if datei.exists():
        return pd.read_csv(datei, index_col=0, parse_dates=[0])
    df = lade()
    datei.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(datei, float_format="%.2f")
    return df


def archiv(start: str = "2016-01-01", ende: str = "2026-11-15") -> pd.DataFrame:
    """ERA5-Stundenwerte für Mining, ~11 Jahre (für die Winterprognose).

    Rückgabe: DataFrame[t2m °C, druck hPa, wind km/h, boden0_7 °C, boden28_100 °C], UTC-Index.
    """
    return _cache(ARCHIV_DATEI, lambda: _hole(
        "https://archive-api.open-meteo.com/v1/archive",
        {"latitude": BREITE, "longitude": LAENGE, "start_date": start, "end_date": ende},
        ARCHIV_VARIABLEN))


def vergleich(start: str = "2026-03-24", ende: str = "2026-10-13") -> pd.DataFrame:
    """Historical-Forecast-Stundenwerte für den Messzeitraum (für den Herkunfts-Check).

    Rückgabe: DataFrame[t2m, druck, wind, boden0, boden6, boden54], UTC-Index.
    """
    return _cache(VERGLEICH_DATEI, lambda: _hole(
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
        {"latitude": BREITE, "longitude": LAENGE, "start_date": start, "end_date": ende},
        VERGLEICH_VARIABLEN))


def herkunfts_check(csv_wetter: pd.DataFrame, api: pd.DataFrame) -> dict:
    """Vergleicht die Wetterspalten der CSV mit den Open-Meteo-Werten für Mining.

    Parameter:
        csv_wetter: Wetter aus der CSV, stündlich (Spalten wie konfig.SP_WETTER)
        api:        Ergebnis von vergleich() oder archiv()

    Rückgabe: {größe: {"r": Korrelation, "mae": mittlere abs. Abweichung, "n": Stunden}}
              für alle Größen, die in beiden vorkommen.

    Bedeutung: r nahe 1 und kleine Abweichung -> die CSV-Wetterdaten stammen sehr wahrscheinlich
    von Open-Meteo für (ungefähr) diesen Ort. Dann ist es zulässig, das Modell aus der Messzeit auf
    die Open-Meteo-Historie anzuwenden -- beide Seiten "sprechen dieselbe Wettersprache".
    """
    a = csv_wetter.copy()
    a.index = a.index.floor("1h")
    a = a.groupby(level=0).mean()
    erg = {}
    for sp in a.columns:
        if sp not in api.columns:
            continue
        paar = pd.concat([a[sp], api[sp]], axis=1, keys=["csv", "api"]).dropna()
        if len(paar) < 24:
            continue
        erg[sp] = {"r": round(float(paar.csv.corr(paar.api)), 4),
                   "mae": round(float((paar.csv - paar.api).abs().mean()), 3),
                   "n": int(len(paar))}
    return erg
