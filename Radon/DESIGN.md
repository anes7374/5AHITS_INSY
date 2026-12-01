# DESIGN.md — Gestaltung der Radon-Auswertung

Grundlage ist das gemeinsame Design-System **„Technischer Bericht“**
([../design/DESIGN-SYSTEM.md](../design/DESIGN-SYSTEM.md), CSS: `../design/bericht.css`).
Dieses Dokument legt nur fest, was die Radon-Seite **zusätzlich** braucht. Entscheidungen dazu:
E-04, E-13, E-14 in [CLAUDE.md](CLAUDE.md).

---

## 1. Erzähllinie

Die Abschnitte beantworten die Fragen in der Reihenfolge, in der ein Bewohner sie stellen würde:

| Nr. | Abschnitt | Frage |
|---|---|---|
| 1 | Überblick | Ist es gefährlich? |
| 2 | Daten und Qualität | Kann ich den Zahlen trauen? |
| 3–5 | Verlauf, Tagesrhythmus, Haus | Wann und wo ist es hoch? |
| 6–7 | Urlaubsexperiment, Wetter | Warum? |
| 8 | Gesundheit | Was heißt das für mich? |
| 9 | Prognose | Was kommt im Winter? |
| 10 | Empfehlungen | Was tun? (fünf Punkte, jeweils mit Belegart) |
| 11 | Methodik | Wie wurde gerechnet? |

Jeder Abschnitt: nummerierte Überschrift, darunter **eine Kernaussage mit Zahl**, höchstens ein
Satz Einleitung. Herleitungen stehen in `CLAUDE.md`, nicht auf der Seite. Vermutungen tragen
`.b-marke.vermutung` (R-03).

**Kürzungen (P-02):** Kleinvielfache auf typische Fälle reduziert — Massenbilanz 3 statt 7 Räume
(Wohnzimmer, Schlafzimmer, Werkstatt), Wetter-Streudiagramme 2 statt 6 (je ein Raum pro
Luftwelt); Empfehlungen 5 statt 8; Diagramm „seit Messende geschätzt“ entfernt. Die Werte aller
Räume bleiben in den Tabellen.

## 2. Datenfarben

### 2.1 Räume — kategorisch, feste Zuordnung

Jeder Raum hat überall dieselbe Farbe, unabhängig davon, welche Räume eingeblendet sind.

| Slot | Raum | hell | dunkel |
|---|---|---|---|
| 1 | Wohnzimmer | `#2a78d6` | `#3987e5` |
| 2 | Küche | `#eb6834` | `#d95926` |
| 3 | Küche-Sockel | `#1baf7a` | `#199e70` |
| 4 | Schlafzimmer | `#eda100` | `#c98500` |
| 5 | Büro | `#e87ba4` | `#d55181` |
| 6 | Technikraum | `#008300` | `#008300` |
| 7 | Werkstatt | `#6250d6` | `#9085e9` |

**Validierung (17.11.2026, dataviz-Validator):** hell — CVD schlechtestes Nachbarpaar ΔE 9,1,
Normalsicht 19,6, Kontrast WARN für Aqua/Gelb/Magenta (< 3:1); dunkel — alles bestanden.
**Pflicht wegen WARN:** Direktbeschriftung am Linienende, „Daten als Tabelle“ bei jeder
Abbildung, Raumname im Tooltip. In Streudiagrammen höchstens 3 Räume gleichzeitig.

### 2.2 Bewertung

Status aus dem Design-System (`.b-status`): unter 100 (WHO) gut · 100–300 erhöht · über 300
(österreichischer Referenzwert) hoch — immer mit Text. Grenzlinien 100 und 300 in Diagrammen
gestrichelt in Textfarbe, beschriftet.

### 2.3 Größen

- **Sequentiell** (Heatmap Stunde × Tag, Korrelation, Modellvergleich): eine Blau-Rampe in
  7 Stufen, im Dunkelmodus eigene Stufen; Zahlen auf Feldern wechseln mit dem Modus die Farbe.
- **Divergierend** (Rangkorrelation): Blau ↔ Rot, Mitte neutral grau.
- **Prognoseband:** Raumfarbe mit 18 % (dunkel 25 %) Deckkraft, Median gestrichelt.

## 3. Diagrammformen je Abschnitt

| Abschnitt | Form | Warum |
|---|---|---|
| Überblick | Kennzahlen + Tabelle mit Mini-Skala 0–320 | eine Antwort je Raum, vergleichbar |
| Daten | Abdeckungs-Heatmap je Sensor und Tag | Lücken und Starts auf einen Blick |
| Verlauf | Linien, darunter eigene Spur für Wetter/CO₂ | keine zweite y-Achse |
| Rhythmus | Tagesgang-Linien, Heatmap Stunde × Tag, Balken | zwei Zeitskalen |
| Haus | Korrelationsmatrix, Ebenen-Skizze | Cluster sichtbar machen |
| Urlaub | Zeitreihe mit markierter Abwesenheit, Fits als Kleinvielfache | Physik gegen Messung |
| Wetter | Klassen-Balken, Streudiagramme, Rangkorrelation | Zusammenhang statt Zeit |
| Gesundheit | Regler → Kennzahlen, Vergleichsbalken | Interaktion beantwortet „für mich“ |
| Prognose | Monatslinie mit Band, Simulator, Modellvergleich | Unsicherheit sichtbar |

## 4. Technik

- Eine HTML-Datei; `export_daten.py` setzt `bericht.css` und alle Ergebnisse ein.
- Diagramme als SVG von Hand (`liniendia`, `balkendia`, `heatmap`), Breite wird beim Zeichnen
  gemessen; Neuzeichnen bei Größenänderung und Theme-Wechsel.
- Prüfung: `visualisierung/pruefen.py` (JS-Fehler, Bedienung, Überlauf bei 390 px).
