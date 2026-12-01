# PROMPTS.md — Protokoll aller Prompts (Radon)

Jeder Prompt an Claude wird hier **gekürzt** festgehalten: was verlangt wurde und was dabei
herauskam. Die Begründungen stehen in [CLAUDE.md](CLAUDE.md), dieses Dokument ist der rote Faden
der Zusammenarbeit. Regel dazu: R-02 in [CLAUDE.md](CLAUDE.md).

---

## P-01 · 17.11.2026 · Projektstart: Radon-Analyse planen

**Prompt (gekürzt):** `CLAUDE.md` aus dem NN-Projekt lesen. Neues Projekt: Radon-Visualisierung zum
Datensatz `radon_sample_data.csv`. Nicht nur ein einfacher Graph, sondern ableiten, was die Daten
bedeuten (Umwelt, Zukunft usw.), gerne eigene Ideen. Zuerst gemeinsam einen reifen Plan, dann
umsetzen. Für das Projekt `CLAUDE.md`, `PROMPTS.md` und `DESIGN.md` führen.

**Rückfragen von Claude und Antworten:**
| Frage | Antwort |
|---|---|
| Form des Endprodukts? | Python-Pipeline + HTML-Story |
| Winterprognose (Winterdaten fehlen)? | Wetterdaten nachladen (Open-Meteo) |
| Eigenes `nn/` mitverwenden? | ja, als Vergleich |
| Versionierung? | ins bestehende Repo `5AHITS_INSY` |
| Standort der Messung? | Mining, Oberösterreich |

**Ergebnis:** Voranalyse der Daten (Abdeckung, Datenqualität, Tagesgang, Raum-Cluster,
"Urlaubsexperiment" im August, Wetter-Korrelationen); Plan mit 11 Kapiteln und 9 Phasen,
vom User freigegeben und danach vollständig umgesetzt:
- Phase 0: `CLAUDE.md`, `PROMPTS.md`, `DESIGN.md`; CSV nach `daten/`; Git-Wurzel nach `INSY/`
  (lokal, noch nicht committet).
- Phase 1–6: Paket `radon/`, `analyse.py` → `ergebnisse/*.json`. Wetterhistorie von Open-Meteo
  (Herkunft der CSV-Wetterdaten bestätigt, r = 0,996). Massenbilanz: Luftwechsel aus Radon und CO₂
  übereinstimmend (0,024/0,025 /h). Wintermodell als Ensemble (Jahresmittel 31–83 Bq/m³),
  Dosis 3,2 mSv/a, 24-h-Modelle inkl. eigenem `nn/` (verlieren gegen einfache Regeln).
- Phase 7–8: `visualisierung/index.html` mit 11 Kapiteln, Dosisrechner und Simulator;
  13 Tests grün; `pruefen.py`: keine JS-Fehler, kein Überlauf bei 390 px.
- Entscheidungen E-01 bis E-13; zwei eigene Fehler gefunden und behoben (NaN in der Gittersuche,
  überdeckte `URL`-Klasse).

---

## P-02 · 17.11.2026 · Commit und Push

**Prompt (gekürzt):** Selbst committen und pushen, GitHub-Pages-Link geben.

**Ergebnis:** Commit `8283f6d` (ohne Claude-Zeile, laut gespeicherter Regel), Push erst im
zweiten Versuch (Verbindungsabbruch, dann HTTP/1.1). Alle vier Pages-Adressen antworten mit 200.

---

## P-03 · 17.11.2026 · Einheitliches Design, Inhalte aussortieren

**Prompt (gekürzt):** Design zu generisch und zu sehr nach KI; einheitliches, professionelles,
cleanes Design, das für alle zukünftigen Projekte gilt; unnötige Inhalte aussortieren.

**Rückfragen von Claude und Antworten:**
| Frage | Antwort |
|---|---|
| Designrichtung? (Bericht / Datenjournalismus / Dashboard) | technischer Bericht |
| Was kürzen? (schwache Befunde / 24-h-Vorhersage / Kapitel zusammenlegen / Wiederholungen) | Wiederholungen kürzen |
| Umfang? | alles inkl. NN-Projekt |

**Ergebnis:** Design-System `../design/` (CSS + Regeln), Radon-Seite, NN-Visualisierung und
Startseite umgestellt; Wiederholungen gekürzt; Prüfung beider Seiten ohne Fehler. E-14,
NN E-42. Regel "alle INSY-Seiten nutzen das Design-System" im Gedächtnis gespeichert.
