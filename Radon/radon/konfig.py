"""
konfig.py -- zentrale Festlegungen: Pfade, Räume, Spaltennamen, Zeitzone.

Alles, was mehr als ein Modul kennen muss, steht hier -- damit z. B. ein umbenannter Raum nur
an einer Stelle geändert wird. Wird von allen anderen Modulen importiert, führt selbst nichts aus.
"""

from pathlib import Path

# ---------------------------------------------------------------------------------------------
# Pfade (relativ zum Projektordner Radon/, unabhängig vom aktuellen Arbeitsverzeichnis)
# ---------------------------------------------------------------------------------------------
PROJEKT = Path(__file__).resolve().parent.parent
DATEN = PROJEKT / "daten"
ROHDATEN = DATEN / "radon_sample_data.csv"
ERGEBNISSE = PROJEKT / "ergebnisse"

# ---------------------------------------------------------------------------------------------
# Zeit
# ---------------------------------------------------------------------------------------------
# WICHTIG: Gerechnet wird immer in UTC (lückenlos, keine doppelte Stunde bei der Umstellung auf
# Winterzeit am 25.10.). Nur für "Uhrzeit des Tages", "Wochentag" und die Anzeige wird nach
# Europe/Vienna umgerechnet -- der Tagesrhythmus der Bewohner richtet sich nach der Ortszeit.
ZEITZONE = "Europe/Vienna"

# ---------------------------------------------------------------------------------------------
# Räume mit Radon-Sensor
# ---------------------------------------------------------------------------------------------
# Schlüssel = kurzer Bezeichner im Code und im JSON, "name" = Anzeige auf der Seite,
# "csv" = Präfix der Spalten in der CSV (so steht es dort, ohne Umlaute).
# Die Reihenfolge ist die feste Farbreihenfolge aus DESIGN.md 3.1 (Slot 1..7) -- nicht ändern,
# sonst wechseln die Räume auf der Seite ihre Farbe.
RAEUME = {
    "wohnzimmer":   {"name": "Wohnzimmer",   "csv": "Wohnzimmer"},
    "kueche":       {"name": "Küche",        "csv": "Kueche"},
    "sockel":       {"name": "Küche-Sockel", "csv": "Kueche - Sockel"},
    "schlafzimmer": {"name": "Schlafzimmer", "csv": "Schlafzimmer"},
    "buero":        {"name": "Büro",         "csv": "Buero"},
    "technikraum":  {"name": "Technikraum",  "csv": "Technikraum"},
    "werkstatt":    {"name": "Werkstatt",    "csv": "Werkstatt"},
}

# Räume mit eigenem Klimasensor (CO2, Temperatur, Druck, Feuchte). Präfix in der CSV.
KLIMA = {
    "kueche":       "Kueche (Luft)",
    "schlafzimmer": "Schlafzimmer",
}

# Spaltensuffixe in der CSV ("<Präfix> – <Suffix>"). Der Trenner ist ein Halbgeviertstrich (–),
# kein Bindestrich -- deshalb steht er hier einmal zentral.
TRENNER = " – "
SP_RADON = "Radon (Bq/m³)"
SP_BETRIEB = "Betriebszeit (min)"
SP_KLIMA = {
    "co2": "CO₂ (ppm)",
    "temp": "Temperatur innen (°C)",
    "druck": "Luftdruck innen (hPa)",
    "feuchte": "rel. Luftfeuchte (%)",
}
SP_WETTER = {
    "t2m": "Temperatur 2 m (°C)",
    "druck": "Luftdruck (hPa)",
    "wind": "Wind 10 m (km/h)",
    "boden0": "Bodentemperatur 0 cm (°C)",
    "boden6": "Bodentemperatur 6 cm (°C)",
    "boden54": "Bodentemperatur 54 cm (°C)",
}

# ---------------------------------------------------------------------------------------------
# Bereinigung (Begründung: E-05 in CLAUDE.md)
# ---------------------------------------------------------------------------------------------
# Nach einem Neustart baut sich der Messwert erst auf (der Sensor mittelt über etwa eine Stunde).
# Werte mit kürzerer Betriebszeit werden verworfen.
ANLAUF_MIN = 60
# Ein Neustart = die Betriebszeit fällt gegenüber dem vorigen Wert um mehr als so viele Minuten.
# (Kleine Rücksprünge um wenige Minuten kommen beim Zusammenführen zweier Messkanäle vor.)
NEUSTART_SPRUNG_MIN = 100
