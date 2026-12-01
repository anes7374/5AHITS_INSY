# Design-System „Technischer Bericht“

Gemeinsame Gestaltung aller INSY-Projektseiten (Startseite, NN-Visualisierung, Radon-Auswertung
und **alle künftigen Projekte**). Quelle der Wahrheit ist [bericht.css](bericht.css); dieses
Dokument erklärt die Regeln dahinter. Eingeführt am 17.11.2026 (Radon E-14, NN E-42).

## 1. Leitidee

Die Seiten sollen aussehen wie ein sauberer technischer Bericht, nicht wie eine App-Vorlage:
Inhalt und Zahlen stehen im Vordergrund, Gestaltung ordnet nur.

| statt … | … so |
|---|---|
| Karten mit Rahmen, Fläche, Schatten, runden Ecken | **Blöcke** mit einer Haarlinie oben (`.b-block`) |
| Pillen, runde Chips, Emoji-Kreise | **eckige** Knöpfe (Radius 3 px) und Kennzeichnungen mit Umriss (`.b-marke`) |
| Großbuchstaben-Überzeilen, Webfonts, Farbverläufe | Systemschrift, normale Schreibweise, Flächen einfarbig |
| lange Aussage als Überschrift | **nummerierte** Überschrift + darunter die **Kernaussage** (`.b-kern`) |
| Diagrammtitel über dem Diagramm | Beschriftung darunter: **„Abb. 6.3 Titel.“** + Erläuterung |
| Kacheln für Kennzahlen | **Kennzahlen** mit starker Oberlinie, Wert über Bezeichnung |
| mehrere Akzentfarben | **eine** Akzentfarbe (`--akzent`) für Links, aktiven Reiter, Regler |

## 2. Token

| Token | hell | dunkel | Verwendung |
|---|---|---|---|
| `--seite` | `#ffffff` | `#1a1a19` | Seiten- und Diagrammfläche |
| `--flaeche` | `#f5f5f3` | `#232322` | Formeln, Eingabeflächen |
| `--text` / `--text-2` / `--text-3` | `#1a1a1a` / `#55554f` / `#8a8984` | `#ecebe7` / `#b9b8b0` / `#8a8984` | Text, Erläuterung, Achsen |
| `--linie` | `#dddcd6` | `#34342f` | Haarlinien |
| `--linie-stark` | `#1a1a1a` | `#ecebe7` | Kopfzeile, Tabellenkopf, Kennzahl-Oberkante |
| `--akzent` | `#1f5fa8` | `#6fa3e6` | einzige Akzentfarbe |
| `--gut` / `--erhoeht` / `--hoch` | `#0ca30c` / `#fab219` / `#d03b3b` | gleich | Status, **nur** mit Text |

Schrift: `--schrift` (Segoe UI Variable / System), `--schrift-mono` (Cascadia Mono / Consolas).
Keine Webfonts: Die Seiten laufen offline und per Doppelklick.
Hell/Dunkel: folgt dem System; ein Umschalter setzt `data-theme` und überstimmt in beide Richtungen.

## 3. Bausteine (Klassen)

| Klasse | Zweck |
|---|---|
| `.b-kopf`, `.b-reiter` | Kopfzeile: Projektname links, nummerierte Reiter, aktiver Reiter unterstrichen |
| `.b-inhalt` | Inhaltsspalte, max. 1080 px, 16 px Rand auf dem Handy |
| `.b-abschnitt-kopf`, `h2 .nr`, `.b-kern`, `.b-einleitung` | Abschnittskopf: „4 Tagesrhythmus“, Kernaussage, ein Satz Einleitung |
| `.b-block` | Inhaltseinheit mit Haarlinie oben |
| `.b-spalten`, `.b-spalten-3` | zwei-/dreispaltig, auf dem Handy einspaltig |
| `.b-kennzahlen`, `.b-kennzahl` | Kennzahlenreihe (4 Spalten, Handy 2) |
| `figure.b-abb`, `.b-abb-nr`, `.b-abb-titel`, `.b-legende` | Abbildung mit Beschriftung darunter |
| `.b-tabelle`, `table.b-tab` | Tabellen: Kopf mit starker Linie, Zahlen rechtsbündig, Tabellenziffern |
| `.b-knopf`, `.b-farbknopf`, `.b-textknopf`, `label.b-regler` | Bedienelemente |
| `.b-anmerkung`, `.b-marke(.vermutung)`, `.b-status` | Hinweis, Belegart (Befund/Vermutung/Quelle), Bewertung |
| `ol.b-liste` | nummerierte Liste mit Haarlinien (Zusammenfassung, Empfehlungen) |
| `.b-tooltip`, `.b-fuss` | Tooltip, Fußzeile |

## 4. Regeln

1. **Nummerierung:** Abschnitte 1, 2, … (Unterkapitel 3.1); Abbildungen „Abb. Abschnitt.n“,
   automatisch in Reihenfolge (Radon: `nummeriere()`).
2. **Farbe trägt Bedeutung, nie Dekoration.** Datenfarben (z. B. Raumfarben, LED-Orange im
   NN-Projekt) definiert das Projekt selbst und validiert sie (dataviz-Validator).
3. **Jedes Diagramm** hat Hover, eine Tabellenansicht („Daten als Tabelle“) und genau eine y-Achse.
4. **Keine Zahl von Hand** auf der Seite — alles kommt aus den Ergebnisdateien des Projekts.
5. **Handybreite 390 px ohne waagrechten Überlauf** (prüfen wie in `Radon/visualisierung/pruefen.py`).

## 5. Einbinden

- **Einzeldatei-Seite (empfohlen für Auswertungen):** In der Vorlage
  `<style>/*__BERICHT_CSS__*/</style>` vor das Projekt-CSS setzen; das Exportskript ersetzt den
  Platzhalter durch `design/bericht.css` (Muster: `Radon/visualisierung/export_daten.py`).
- **Statische Seite:** `<link rel="stylesheet" href="design/bericht.css">` (Muster: `index.html`).

**Fallstrick:** In Kommentaren von `bericht.css` nie die Zeichenfolge Stern-Schrägstrich
schreiben — sie beendet den Kommentar, der Rest wird als kaputtes CSS gelesen und verschluckt die
Token (so passiert, Radon E-14).
