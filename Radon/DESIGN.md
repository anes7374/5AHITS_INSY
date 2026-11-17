# DESIGN.md — Gestaltung der Radon-Story

Wie die Seite `visualisierung/index.html` aussieht, erzählt und bedient wird. Änderungen am Design
werden hier nachgezogen und — wenn sie eine Entscheidung sind — in [CLAUDE.md](CLAUDE.md) begründet.

---

## 1. Leitidee

**"Was die Luft im Haus erzählt."** Die Seite beantwortet Fragen in der Reihenfolge, in der ein
Bewohner sie stellen würde:

1. *Ist es gefährlich?* → Kurzfassung mit Ampel
2. *Kann ich den Zahlen trauen?* → Daten & Qualität
3. *Wann und wo ist es hoch?* → Verlauf, Rhythmus, Haus als System
4. *Warum?* → Urlaubsexperiment (Physik), Wetter & Umwelt
5. *Was heißt das für mich?* → Gesundheit
6. *Was kommt?* → Zukunft (Winter, 24 h, Szenarien)
7. *Was tun?* → Empfehlungen
8. *Wie wurde gerechnet?* → Methodik & Nachweis

Jedes Kapitel beginnt mit **einer Aussage als Überschrift** ("Radon steigt jede Nacht bis 6 Uhr"),
nicht mit einem Thema ("Tagesgang"). Darunter höchstens ein Satz Erklärung (wie NN-Projekt E-28);
Herleitungen stehen in `CLAUDE.md`, nicht auf der Seite. Hypothesen tragen ein sichtbares Etikett
"Vermutung" (R-03).

## 2. Aufbau und Navigation

- Kompakte Kopfzeile mit Titel und Tabs (Muster aus NN-Projekt E-35), immer genau ein Kapitel sichtbar,
  Adresse merkt sich das Kapitel (`#urlaub`, `#zukunft`).
- Tabs: **Überblick · Daten · Verlauf · Rhythmus · Haus · Urlaub · Wetter · Gesundheit · Zukunft ·
  Was tun · Methodik**. Auf Handybreite scrollt die Tab-Leiste waagrecht (nur die Leiste, nie die Seite).
- Inhalt max. 1100 px breit, 16 px Seitenrand auf dem Handy, Diagramme füllen die Breite (SVG mit `viewBox`).
- Filter (Räume ein/aus, Zeitraum) stehen **in einer Zeile über** dem Diagramm, nicht daneben.

## 3. Farbsystem

Methode und Werte aus dem `dataviz`-Skill (Referenzpalette), mit `validate_palette.js` geprüft.

### 3.1 Räume — kategorisch, feste Zuordnung

Jeder Raum hat **überall dieselbe Farbe**, unabhängig davon, welche Räume gerade eingeblendet sind
("Farbe folgt dem Objekt, nie dem Rang").

| Slot | Raum | hell | dunkel |
|---|---|---|---|
| 1 | Wohnzimmer | `#2a78d6` | `#3987e5` |
| 2 | Küche | `#eb6834` | `#d95926` |
| 3 | Küche-Sockel | `#1baf7a` | `#199e70` |
| 4 | Schlafzimmer | `#eda100` | `#c98500` |
| 5 | Büro | `#e87ba4` | `#d55181` |
| 6 | Technikraum | `#008300` | `#008300` |
| 7 | Werkstatt | `#6250d6` | `#9085e9` |

**Validierung (17.11.2026):** hell — Helligkeit, Chroma, CVD (schlechtestes Nachbarpaar ΔE 9,1) und
Normalsicht (19,6) bestanden; Kontrast **WARN** für Aqua, Gelb, Magenta (< 3:1 auf hellem Grund).
Dunkel — alles bestanden (CVD 8,4, Normalsicht 19,3).
**Folge der WARN-Stufe (Pflicht):** Linien werden am Ende direkt beschriftet, jede Grafik hat eine
Tabellenansicht, und der Tooltip nennt den Raum im Klartext. Farbe trägt Identität nie allein.

**Gilt nur für Linien/Balken (Nachbarpaare).** In Streudiagrammen werden höchstens 3 Räume
gleichzeitig farbig gezeigt; mehr → Kleinvielfache (ein Feld pro Raum).

### 3.2 Radon-Bewertung — Status, mit Symbol und Text

| Stufe | Bereich (Bq/m³) | Farbe | Symbol + Text |
|---|---|---|---|
| gut | < 100 | `#0ca30c` | ✓ "unter WHO-Empfehlung" |
| erhöht | 100–300 | `#fab219` | ! "über WHO-Empfehlung" |
| hoch | > 300 | `#d03b3b` | ▲ "über österr. Referenzwert" |

Statusfarben sind reserviert: Sie erscheinen nur bei Bewertungen (Ampel, Grenzlinien), nie als
Raumfarbe. Grenzlinien 100 und 300 in Diagrammen: dünn gestrichelt, in Textfarbe, beschriftet.

### 3.3 Größen

- **Sequentiell** (Heatmap Stunde × Tag, Kalender): ein Farbton Blau, Stufen 100 → 700, hell = wenig.
  Im Dunkelmodus eigene Stufen, nicht automatisch invertiert.
- **Divergierend** (Korrelationsmatrix, Abweichung vom Mittel): Blau ↔ Rot, Mitte neutral grau
  (`#f0efec` hell / `#383835` dunkel), gleich viele Stufen je Seite.

### 3.4 Flächen und Schrift

| Rolle | hell | dunkel |
|---|---|---|
| Seite | `#f9f9f7` | `#0d0d0d` |
| Karte / Diagrammfläche | `#fcfcfb` | `#1a1a19` |
| Text primär | `#0b0b0b` | `#f0efec` |
| Text sekundär | `#52514e` | `#c3c2b7` |
| Achsen / gedämpft | `#898781` | `#898781` |
| Gitterlinie | `#e1e0d9` | `#2c2c2a` |
| Grundlinie | `#c3c2b7` | `#383835` |

Schrift: Systemschrift (`system-ui, "Segoe UI", sans-serif`), kein Webfont → offline gleich.
Ziffern in Tabellen und Achsen `tabular-nums`. Text nie in Raumfarbe, nur daneben ein Farbpunkt.
Hell/Dunkel folgt dem System, Umschalter in der Kopfzeile (`data-theme`), beide Richtungen.

## 4. Diagrammformen je Kapitel

| Kapitel | Hauptform | Warum diese Form |
|---|---|---|
| Überblick | Kennzahlkacheln je Raum + Ampel | eine Antwort, kein Diagramm nötig |
| Daten | Abdeckungs-Zeitleiste (Gantt) mit Neustart-Markern | zeigt Lücken und Starts auf einen Blick |
| Verlauf | Linien (Stundenmittel), darunter getrennte Spur Wetter/CO₂ mit gemeinsamer Zeitachse | **keine zweite y-Achse** — andere Einheit = eigenes Feld |
| Rhythmus | Heatmap Stunde × Datum; Tagesgang-Linien; Wochentag-Balken | Muster in zwei Zeitskalen |
| Haus | Korrelationsmatrix (divergierend) + Hausskizze mit Räumen | Cluster sichtbar machen |
| Urlaub | Messpunkte + gefittete Kurve je Raum, Kleinvielfache | Physik gegen Messung |
| Wetter | Streudiagramme Kleinvielfache (Treiber × Raum-Cluster) mit Fitlinie | Zusammenhang, nicht Zeit |
| Gesundheit | Rechner mit Reglern → Kennzahl mSv/a + Vergleichsbalken | Interaktion beantwortet "für mich" |
| Zukunft | Monatslinie Messung + Prognose mit Band; Modellvergleich als Balken; Simulator | Unsicherheit sichtbar |
| Was tun | Liste mit Zahl je Empfehlung | Handlung, kein Diagramm |
| Methodik | Tabellen | Nachprüfbarkeit |

## 5. Mark-Regeln

- Linien 2 px, Punkte ≥ 8 px, Balken mit 4 px gerundetem Ende an der Grundlinie, 2 px Abstand zwischen Flächen.
- Gitter und Achsen zurückhaltend; Achsen beschriftet mit Einheit.
- Beschriftung selektiv: Linienende, Maximum, Grenzwerte — nie eine Zahl an jedem Punkt.
- Prognosebereiche: Band in Raumfarbe mit 20 % Deckkraft, Prognoselinie gestrichelt, Übergang
  Messung → Prognose mit senkrechter Linie "heute".

## 6. Interaktion

- **Jedes Diagramm hat Hover:** Linien mit Fadenkreuz + Tooltip (alle Räume zum Zeitpunkt),
  Zellen/Balken/Punkte mit Tooltip. Trefferflächen größer als die Markierung; auf Touch per Tippen.
- Zoom im Verlauf per Ziehen, Doppelklick setzt zurück.
- Jede Grafik: Schalter "Tabelle" zeigt dieselben Zahlen als Tabelle.
- Regler (Gesundheit, Simulator) rechnen sofort, ohne "Berechnen"-Knopf.

## 7. Barrierefreiheit und Technik

- Identität nie nur über Farbe (Direktbeschriftung, Legende, Tabelle).
- `prefers-reduced-motion`: keine Animationen.
- Eine HTML-Datei, Daten als eingebettetes JSON, keine externen Skripte oder Schriften → läuft per
  Doppelklick und offline.
- Vor Abgabe: Screenshots hell, dunkel und Handybreite per Headless-Edge ansehen (Überlappungen,
  abgeschnittene Beschriftungen).
