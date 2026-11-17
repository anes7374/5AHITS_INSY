"""
radon -- Auswertung der Radon-, Raumklima- und Wetterdaten aus Mining (OÖ).

Module (in der Reihenfolge der Pipeline, siehe Plan/Phasen in CLAUDE.md):
    konfig       Pfade, Raumnamen, Spaltenzuordnung, Zeitzone
    laden        CSV einlesen und in Geräte-Tabellen aufteilen          (Phase 1)
    bereinigung  Anlaufphasen nach Neustarts entfernen, Stundenmittel   (Phase 1)
    wetter       Open-Meteo-Wetterhistorie laden und cachen             (Phase 2)
    physik       Massenbilanz, Luftwechsel, Lüftungsereignisse          (Phase 4)
    dosis        Strahlendosis und Lungenkrebsrisiko                     (Phase 5)
    modelle      Kurzfrist- und Winterprognose, Szenarien               (Phase 6)
    quellen      externe Werte (Grenzwerte, Faktoren) mit Fundstelle    (R-03)

Ausführen wird nicht dieses Paket, sondern `analyse.py` im Projektordner.
"""
