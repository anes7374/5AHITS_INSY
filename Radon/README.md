# Radon im Haus — Mining (OÖ), März bis Oktober 2026

Auswertung von 229 403 Messzeilen aus sieben Radonsensoren, zwei Raumklimasensoren und
Wetterdaten. Ziel ist nicht nur ein Diagramm, sondern Ableitungen: Was bedeuten die Werte für die
Gesundheit, was treibt sie, wie sieht der Winter aus, was sollte man tun?

**Ergebnis ansehen:** `visualisierung/index.html` per Doppelklick öffnen (offline, eine Datei).

## Wichtigste Befunde

| | |
|---|---|
| Jahresmittel (Prognose) | 31–83 Bq/m³ je Raum, kein Raum nahe am Referenzwert 300; Schlafzimmer am höchsten |
| Winter | im Jänner 100–150 Bq/m³ in den Wohnräumen erwartet (eher Untergrenze) |
| Urlaubsexperiment | ohne Lüften ~360 Bq/m³; Luftwechsel des geschlossenen Hauses 0,02/h, aus Radon und CO₂ übereinstimmend |
| Rhythmus | Maximum um 6 Uhr (1,5 × Tagesmittel), Lüften senkt um ~45 % |
| Treiber | Kälte (Kamineffekt) in den Wohnräumen; Technikraum/Werkstatt umgekehrt |
| Dosis | ~3,2 mSv/Jahr (ICRP 137), etwa der österreichische Radon-Durchschnitt |

## Ausführen

Voraussetzung: Python 3.14 mit pandas, numpy, scipy, scikit-learn (`py -3.14`), Microsoft Edge
nur für die Prüfung. Für das Vergleichsmodell wird `../Neuronales Netz/nn/` mitbenutzt.

```
py -3.14 analyse.py                      alle Analysen -> ergebnisse/*.json (~1 min)
py -3.14 analyse.py --schnell            ohne eigenes NN, weniger Bootstrap (~10 s)
py -3.14 visualisierung/export_daten.py  JSON + vorlage.html -> visualisierung/index.html
py -3.14 -m pytest                       Tests
py -3.14 visualisierung/pruefen.py       jedes Kapitel in Edge: JS-Fehler, Überlauf bei 390 px
```

Die Wetterhistorie wird beim ersten Lauf von Open-Meteo geladen und in `daten/` gespeichert;
danach läuft alles offline.

## Dateien

```
daten/                  radon_sample_data.csv (Rohdaten), wetter_mining_*.csv (Open-Meteo-Cache)
radon/                  Paket: konfig, laden, bereinigung, wetter, physik, dosis, modelle, quellen
analyse.py              Pipeline -> ergebnisse/
visualisierung/         vorlage.html, export_daten.py -> index.html, pruefen.py
tests/                  pytest mit konstruierten Daten bekannter Lösung
CLAUDE.md               Entscheidungsprotokoll (warum)
PROMPTS.md              Prompt-Protokoll (was)
DESIGN.md               Gestaltung der Seite
```
