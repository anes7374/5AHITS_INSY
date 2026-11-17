"""
quellen.py -- alle externen Zahlen mit Fundstelle (Regel R-03 in CLAUDE.md).

Nichts hiervon stammt aus den Messdaten. Jeder Wert hat eine Quelle, die auf der Seite im Kapitel
"Methodik" mit angezeigt wird (Liste QUELLEN unten wird ins JSON exportiert).
Recherchiert am 17.11.2026; bei Zweifeln die angegebene Fundstelle prüfen.
"""

# ---------------------------------------------------------------------------------------------
# Bewertungsschwellen (Bq/m³, Jahresmittel)
# ---------------------------------------------------------------------------------------------
REFERENZWERT_AT = 300      # Radonschutzverordnung (RnV) § 3, BGBl. II Nr. 470/2020:
                           # Referenzwert für Aufenthaltsräume in Wohngebäuden, Jahresmittel
WHO_EMPFEHLUNG = 100       # WHO Handbook on Indoor Radon (2009): Referenzwert möglichst 100,
                           # wo nicht möglich höchstens 300
FOERDER_SCHWELLE_OOE = 500 # Land OÖ: Sanierungsförderung 20 % ab Jahresmittel > 500 Bq/m³

# ---------------------------------------------------------------------------------------------
# Dosis
# ---------------------------------------------------------------------------------------------
# ICRP Publication 137 (2017): 3 mSv je mJ·h/m³ ≈ 10 mSv/WLM. Mit dem Gleichgewichtsfaktor
# F = 0,4 (Standardannahme für Gebäude) entspricht das 6,9·10⁻⁶ mSv je Bq·h/m³ Radongas.
DOSIS_ICRP137 = 6.9e-6     # mSv / (Bq·h/m³), F = 0,4 bereits enthalten
# UNSCEAR 2000, Annex B: 9 nSv je Bq·h/m³ EEC (gleichgewichtsäquivalente Konzentration);
# mit F = 0,4 -> 3,6·10⁻⁶ mSv je Bq·h/m³ Radongas. Ältere, niedrigere Schätzung -> Untergrenze.
DOSIS_UNSCEAR = 9e-6 * 0.4
GLEICHGEWICHTSFAKTOR = 0.4
STUNDEN_JAHR = 8760
AUFENTHALT_ZUHAUSE_H = 7000  # übliche Annahme (UNSCEAR/ICRP) für Stunden pro Jahr zu Hause

RADON_DOSIS_AT_MSV = 3.0   # AGES / BMK "Radioaktivität und Strahlung in Österreich 2023":
                           # Radon trägt im Mittel ca. 3 mSv/Jahr zur Strahlenbelastung bei

# ---------------------------------------------------------------------------------------------
# Lungenkrebsrisiko
# ---------------------------------------------------------------------------------------------
# Darby et al., BMJ 2005;330:223 (gepoolte europäische Fall-Kontroll-Studien, 13 Studien):
# relatives Risiko +16 % je 100 Bq/m³ langjährigem Mittel (95 %-KI 5-31 %), linear, ohne Schwelle.
RR_JE_100 = 0.16
RR_JE_100_KI = (0.05, 0.31)
# Ebenda: kumulatives absolutes Lungenkrebsrisiko bis 75 Jahre bei 0 / 100 / 400 Bq/m³
ABS_RISIKO_75 = {
    "nichtraucher": {0: 0.41, 100: 0.47, 400: 0.67},   # Prozent
    "raucher":      {0: 10.1, 100: 11.6, 400: 16.0},   # lebenslang ~15-24 Zigaretten/Tag
}
LUNGENKREBS_AT_RADON = "ca. 10 % der Lungenkrebsfälle, ca. 400-500 pro Jahr"  # Land OÖ; BMLUK

# ---------------------------------------------------------------------------------------------
# Region
# ---------------------------------------------------------------------------------------------
REGION = {
    "gemeinde": "Mining", "bezirk": "Braunau am Inn", "land": "Oberösterreich",
    "status": "Radonvorsorgegebiet",
    "status_text": ("In Oberösterreich sind alle Gemeinden außer jenen im Bezirk Ried im Innkreis "
                    "Radonvorsorgegebiet (RnV Anlage 1 B): Bei Neubauten sind vorbeugende "
                    "Radonschutzmaßnahmen vorzusehen. Die 37 Radonschutzgebiete Oberösterreichs "
                    "liegen vor allem im Mühlviertel (Granit)."),
}
MESSUNG_OOE = ("Radon-Langzeitmessungen (6 Monate, Winterhalbjahr empfohlen) für Privathaushalte "
               "bietet die AGES-Radonfachstelle Linz kostenlos an (vom Bund finanziert).")

# ---------------------------------------------------------------------------------------------
# Physik
# ---------------------------------------------------------------------------------------------
HALBWERTSZEIT_RN222_TAGE = 3.8235   # Rn-222, z. B. NNDC/NUBASE

QUELLEN = [
    {"id": "rnv", "text": "Radonschutzverordnung (RnV), BGBl. II Nr. 470/2020, § 3 und Anlage 1",
     "url": "https://www.ris.bka.gv.at/Dokumente/BgblAuth/BGBLA_2020_II_470/BGBLA_2020_II_470.html"},
    {"id": "vorsorge", "text": "BMLUK: Gemeinden im Radonvorsorgegebiet",
     "url": "https://www.bmluk.gv.at/themen/klima-und-umwelt/strahlenschutz/radon/gemeinden-vorsorgegebiet.html"},
    {"id": "ooe", "text": "Land Oberösterreich: Was ist Radon? (Fälle, Förderung, Messung)",
     "url": "https://www.land-oberoesterreich.gv.at/radon.htm"},
    {"id": "who", "text": "WHO Handbook on Indoor Radon: A Public Health Perspective (2009)",
     "url": "https://www.who.int/publications/i/item/9789241547673"},
    {"id": "icrp", "text": "ICRP Publication 137 (2017); Umrechnung siehe ICRPaedia: Calculating Radon Doses",
     "url": "https://icrpaedia.org/Calculating_Radon_Doses"},
    {"id": "unscear", "text": "UNSCEAR 2000 Report, Annex B: Exposures from natural radiation sources",
     "url": "https://www.unscear.org/unscear/en/publications/2000_1.html"},
    {"id": "darby", "text": "Darby S. et al.: Radon in homes and risk of lung cancer, BMJ 2005;330:223",
     "url": "https://doi.org/10.1136/bmj.38308.477650.63"},
    {"id": "ages", "text": "AGES: Radon (Strahlenbelastung ca. 3 mSv/Jahr, Lungenkrebsanteil)",
     "url": "https://www.ages.at/ages/presse/news/detail/7-november-ist-europaeischer-radontag"},
    {"id": "openmeteo", "text": "Open-Meteo: Historical Weather API (ERA5) und Historical Forecast API",
     "url": "https://open-meteo.com/en/docs/historical-weather-api"},
]
