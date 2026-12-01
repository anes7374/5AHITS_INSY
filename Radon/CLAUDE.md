# CLAUDE.md — Entscheidungs- und Arbeitsprotokoll (Radon)

Dieses Dokument wird **laufend** mitgeführt. Jede wichtige Entscheidung, jeder relevante
Gedankenschritt und jede Abweichung vom Plan wird hier festgehalten — direkt beim Treffen der
Entscheidung, nicht nachträglich.

**Format jedes Eintrags:** Entscheidung → Begründung → verworfene Alternative(n).

Verwandte Dokumente: [PROMPTS.md](PROMPTS.md) (was verlangt und geliefert wurde),
[DESIGN.md](DESIGN.md) (wie die Seite aussieht und erzählt).

---

## Verbindliche Arbeitsregeln

Übernommen aus dem NN-Projekt (`../Neuronales Netz/CLAUDE.md`, R-01/R-02) und um R-03 ergänzt.
Sie gelten für jede Änderung — Python und JavaScript —, ohne dass sie neu verlangt werden müssen.

### R-01: Code wird so kommentiert, dass ein Mensch ihn im Nachhinein versteht

Maßstab: Jemand, der die Aufgabe kennt, den Code aber nie gesehen hat, versteht ohne Rückfrage,
**was** der Code macht und **warum**.

1. **Dateikopf:** Zweck der Datei, welche Phase/welches Kapitel sie umsetzt, wie man sie ausführt.
2. **Jede Klasse und Funktion** hat einen Docstring: was sie tut, Parameter (Bedeutung, Einheit,
   Form — z. B. "Series, stündlich, Bq/m³"), Rückgabe, Seiteneffekte (z. B. "schreibt Datei").
3. **Physik und Statistik werden ausgeschrieben:** Wo eine Formel umgesetzt wird, steht sie im
   Kommentar (z. B. `dC/dt = Q − (λ_v + λ_Rn)·C`), mit Einheiten und Quelle der Konstanten.
4. **Warum vor Was:** Nicht-offensichtliche Stellen erklären den Grund
   (z. B. `# 0-Werte nach Neustart sind keine Messung, sondern die Anlaufphase des Sensors`).
5. **Einheiten immer dabei:** Bq/m³, h⁻¹, mSv/a, °C, hPa — in Namen oder Kommentar.
6. **Fallstricke markieren** mit `WICHTIG:` (z. B. Zeitzonen, Sommerzeit-Umstellung, Datenleck
   zwischen Trainings- und Testzeitraum).
7. **Kommentare wandern mit:** Ändert sich Code, ändert sich der Kommentar im selben Schritt.

Sprache: Markdown, Docstrings, Kommentare, Ausgaben und Seitentexte deutsch; Bezeichner im Code
dürfen englisch oder deutsch sein, aber einheitlich pro Modul.

### R-02: Jeder Prompt wird in `PROMPTS.md` protokolliert

Eintrag `P-xx` mit Datum, gekürzter Fassung des Prompts, Rückfragen samt Antworten und Ergebnis.
Angelegt zu Beginn der Arbeit, am Ende mit dem Ergebnis ergänzt.
Abgrenzung: `PROMPTS.md` = **was**, `CLAUDE.md` = **warum**.

### R-03: Jede Aussage ist belegt — Befund, Quelle oder Hypothese

Die Seite soll aus den Daten **ableiten**, nicht nur zeigen. Damit das ehrlich bleibt:

1. **Befund** = mit einer Zahl aus den Daten belegt, die ein Skript in `ergebnisse/` erzeugt hat.
   Keine Zahl auf der Seite ist von Hand eingetippt.
2. **Externe Werte** (Referenzwerte, Dosiskoeffizienten, Risikofaktoren, Radonpotenzial der Region)
   stehen mit Fundstelle in `radon/quellen.py` bzw. auf der Seite im Kapitel "Methodik".
3. **Hypothesen** (z. B. "Technikraum und Werkstatt liegen im Keller") werden auf der Seite und
   hier ausdrücklich als Vermutung gekennzeichnet, zusammen mit dem Indiz.
4. **Prognosen** zeigen immer ein Unsicherheitsband und ihre Annahmen.

---

## 2026-11-17 — Projektstart

### E-01: Ausgangslage und Ziel

**Daten:** `daten/radon_sample_data.csv`, 229 403 Zeilen, 24.03.–13.10.2026 (UTC und Wiener Zeit),
Standort Mining (Bezirk Braunau, OÖ). 7 Radon-Sensoren (Büro, Küche, Küche-Sockel, Schlafzimmer,
Technikraum, Werkstatt, Wohnzimmer) mit Betriebszeit, Innenklima in Küche und Schlafzimmer
(Druck, Temperatur, CO₂, ab 10.07. Feuchte), Wetter stündlich (T 2 m, Druck, Wind,
Bodentemperatur 0/6/54 cm). Jede Zeile enthält nur die Werte **eines** Geräts (lange Tabelle im
breiten Format), Raster ≈ 10 min.

**Ziel (User):** Nicht nur visualisieren, sondern ableiten: Was bedeuten die Werte (Gesundheit,
Umwelt)? Was treibt sie? Wie sieht die Zukunft aus? Eigene Ideen sind erwünscht.

### E-02: Entscheidungen des Users zur Form (P-01)

| Frage | Entscheidung |
|---|---|
| Endprodukt | Python-Pipeline + eigenständige interaktive HTML-Story |
| Winter/Zukunft | Wetterhistorie von Open-Meteo für Mining nachladen, Modell darauf anwenden |
| Eigenes NN | `nn/` aus dem NN-Projekt als Vergleichsmodell in der Prognose |
| Versionierung | ins bestehende Repo `5AHITS_INSY` |

**Begründung HTML-Story:** bewährtes Muster aus dem NN-Projekt (E-23 dort): Python rechnet, ein
Exportskript schreibt alle Ergebnisse als JSON in eine einzige HTML-Datei → läuft per Doppelklick
(`file://`), offline und auf GitHub Pages.
**Verworfen:** Quarto-Bericht (weniger interaktiv; kann später als Doku folgen), Streamlit
(braucht laufenden Server, schlecht weiterzugeben).

### E-03: Befunde der Voranalyse bestimmen die Kapitel

Vor dem Plan wurden die Daten mit pandas grob ausgewertet (nur lesend). Die Befunde, die den
Kapitelaufbau tragen:

- **Zwei Cluster:** Büro/Küche/Schlafzimmer/Wohnzimmer korrelieren stündlich mit r = 0,82–0,97,
  Technikraum/Werkstatt untereinander mit 0,98, zum Wohnbereich nur mit ≈ 0,53.
  *Hypothese:* Technikraum und Werkstatt liegen im Keller bzw. auf einer eigenen Luftebene.
- **Sockel-Effekt:** Küche-Sockel liegt im Median beim 1,48-Fachen der Küche → bodennah höher,
  Hinweis auf den Eintrittspfad.
- **Tagesgang:** Maximum um 6 Uhr, deutlicher Abfall um 7 Uhr (vermutlich Morgenlüften),
  Minimum am späten Nachmittag. Freitag ist in allen Räumen der niedrigste Wochentag.
- **Natürliches Experiment 1.–6. August:** CO₂ in Küche und Schlafzimmer ≈ 410–440 ppm, also
  Außenluftniveau → niemand zu Hause, nicht gelüftet. Radon steigt in **allen** Räumen auf
  300–400 Bq/m³. Daran lässt sich die Massenbilanz fitten (Luftwechsel, Zustrom).
- **Datenqualität:** 6–12 Neustarts je Sensor (Betriebszeit fällt auf 0), danach 0-Werte in der
  Anlaufphase; Lücken bis 38,7 h; die Küche startet mit 560–700 Bq/m³ in den ersten Stunden.
- **Winter fehlt:** Mittel März–Oktober 37–61 Bq/m³ je Raum. Ein Jahresmittel — die Größe, auf
  die sich der österreichische Referenzwert bezieht — braucht deshalb eine Winterprognose.

### E-04: Projektdokumente und Ordner

**Entscheidung:** `CLAUDE.md`, `PROMPTS.md`, `DESIGN.md` im Projektordner `Radon/`; die CSV
wandert nach `daten/`. Struktur wie im Plan: Paket `radon/`, `analyse.py` → `ergebnisse/*.json`,
`export_daten.py` → `visualisierung/index.html`, Tests in `tests/`.

**Begründung:** Gleiches Muster wie im NN-Projekt, damit sich beide Abgaben gleich lesen.
`DESIGN.md` ist neu: Bei einer Datenstory entscheidet die Gestaltung (Farben je Raum,
Grenzwert-Skala, Kapitelreihenfolge) mit über die Aussage — das soll nachvollziehbar festgelegt
sein, nicht im CSS verstreut.

## 2026-11-17 — Phase 0: Repo und Gerüst

### E-06: Git-Wurzel nach `INSY/` (Wahl des Users: bestehendes Repo)

`.git` aus `Neuronales Netz/` eine Ebene höher verschoben; Git erkennt 91 Umbenennungen, Inhalte
unverändert, NN-Tests danach 70/70 grün. Startseite `INSY/index.html` verlinkt beide Projekte.
Details und Folgen für die NN-Adressen: E-41 in `../Neuronales Netz/CLAUDE.md`.
Noch nicht committet/gepusht — wartet auf Freigabe des Users.

## 2026-11-17 — Phase 1: Laden und Bereinigen

### E-05: Nur die Anlaufphase fällt weg — Nullen und hohe Märzwerte sind echt

**Messung** (alle Neustarts aller Sensoren mit Betriebszeit, Mittel nach Betriebszeit-Fenster):
Nach einem Neustart liefert der Sensor nach 10–29 min den ersten Wert ≠ 0; in der ersten Stunde
schwanken die Werte stark und bauen sich auf (Küche-Sockel am 30.03.: 4 → 69 → 190 → 357 → 493 in
der ersten Stunde und 45 min). Danach sind sie stabil.

**Entscheidung:**
- R1: Werte mit Betriebszeit < 60 min werden verworfen (zusammen 428 von 193 447 Meldungen).
- R2: **Nullen bleiben.** 0 tritt auch bei Betriebszeiten von Tagen bis Wochen auf (Technikraum
  567-mal, Werkstatt 712-mal), und zwar in Phasen sehr niedriger Werte (Technikraum Anfang April:
  Nachbarwerte 2–10 Bq/m³). Das ist "unter der Anzeigeschwelle", kein Ausfall.
- R3: Lücken bleiben Lücken, keine Interpolation.
- Neustart = Betriebszeit fällt um > 100 min (kleine Rücksprünge 185 → 180 kommen vor).

**Korrektur der Voranalyse:** Dort waren alle Nullen verworfen worden — das hätte die Mittelwerte
nach oben verzerrt (z. B. Technikraum). Werte im Plan/E-03 ("37–61 Bq/m³") waren damit leicht zu
hoch; neu: 37–60 Bq/m³ (Stundenmittel März–Oktober, Büro 36,9 … Küche-Sockel 60,4).

**Ausdrücklich nicht entfernt:** die hohen Küchenwerte Ende März (bis 707 Bq/m³). Sie sind echt:
Wohnzimmer und Büro steigen in denselben kalten Nächten mit (28.03., −1 °C außen: Küche 446,
Wohnzimmer 342 im 6-h-Mittel) und fallen tagsüber gemeinsam. Das ist das Heizperioden-/
Kamineffekt-Signal — genau die Information, die die Winterprognose braucht.

**Verworfen:** eine "Kalibrierphase" in den ersten Tagen pauschal entfernen (im Plan noch als
Vermutung) — die Daten zeigen keinen Gerätefehler, sondern Physik.

## 2026-11-17 — Phase 2: Wetterhistorie

### E-07: Open-Meteo für das Gemeindezentrum Mining — Herkunft der CSV-Wetterdaten bestätigt

**Entscheidung:** `radon/wetter.py` lädt zwei Datensätze für 48,28 °N / 13,17 °E (Gemeindezentrum
Mining, öffentliche Geografie — nicht das Haus) und speichert sie in `daten/`:
- `wetter_mining_era5.csv`: ERA5-Reanalyse 01.01.2016–15.11.2026, 95 328 Stunden, keine Lücken.
  Grundlage der Winterprognose.
- `wetter_mining_vergleich.csv`: Open-Meteo "Historical Forecast" für den Messzeitraum, mit
  denselben Bodentiefen wie die CSV (0/6/54 cm).

**Herkunfts-Check** (4 818 gemeinsame Stunden, CSV ↔ Historical Forecast):
T 2 m r = 0,996 (MAE 0,5 °C), Druck r = 0,999 (0,3 hPa), Boden 54 cm r = 0,999, Boden 6 cm 0,995,
Wind r = 0,94. **Folgerung:** Die Wetterspalten der CSV stammen von Open-Meteo für diesen Ort.
CSV ↔ ERA5: T 2 m r = 0,982 (MAE 1,0 °C), Druck 0,997, **Wind nur 0,82** (ERA5 rechnet auf ~25 km
und glättet den Wind).

**Folge für die Prognose:** Das Wintermodell nutzt vor allem Temperatur (und Druck); Wind geht
nur ein, wenn er nachweislich etwas erklärt, und dann über eine Umrechnung ERA5 → CSV-Skala aus der
Überlappung.

**Verworfen:** GeoSphere Austria (ZAMG) Stationsdaten — amtlich, aber Station Braunau/Ranshofen ist
nicht derselbe Datenursprung wie die CSV; Open-Meteo passt nachweislich 1 : 1.

### E-08: Erste Treiberanalyse — Wohnräume und Keller reagieren entgegengesetzt auf Temperatur

Tagesmittel ohne Abwesenheitstage, gruppiert nach Außentemperatur (Tagesmittel):

| T außen | n Tage | Wohnzimmer | Küche | Technikraum | Werkstatt |
|---|---|---|---|---|---|
| ≤ 5 °C | 7 | 105 | 138 | 14 | 14 |
| 5–10 °C | 17 | 54 | 62 | 13 | 15 |
| 10–15 °C | 53 | 38 | 34 | 25 | 30 |
| 15–20 °C | 61 | 30 | 27 | 34 | 36 |
| 20–25 °C | 50 | 36 | 34 | 96 | 99 |
| > 25 °C | 9 | 73 | 71 | 110 | 116 |

**Befund:** Wohnräume steigen bei Kälte stark (Kamineffekt: warme Innenluft steigt auf, Unterdruck
unten saugt Bodenluft an). Technikraum/Werkstatt verhalten sich umgekehrt: niedrig bei Kälte, hoch
im Sommer. *Vermutung:* Diese Räume liegen im Keller bzw. erdberührt und werden im Winter anders
belüftet (oder im Sommer kühler als außen → umgekehrte Luftströmung). Wird im Kapitel "Haus" als
Vermutung geführt (R-03).

**Folge:** Das Wintermodell braucht für beide Gruppen eine eigene, nicht-lineare Abhängigkeit von
der Temperatur (Heizgradtage-Term für Kälte, Kühlgradtage-Term für Hitze), und die Prognose für
den Winter beruht für die Kälteseite auf nur 24 Tagen unter 10 °C — das Unsicherheitsband muss
das zeigen.

ERA5-Klima Mining 2016–2025, Monatsmittel T 2 m: Jan 0,4 · Feb 2,9 · Mär 5,7 · Apr 9,8 · Mai 13,9 ·
Jun 19,2 · Jul 20,1 · Aug 19,9 · Sep 15,5 · Okt 10,7 · Nov 4,5 · Dez 1,7 °C.

## 2026-11-17 — Phase 4: Physik (Urlaubsexperiment)

### E-09: Zwei unabhängige Messungen des Luftwechsels stimmen überein — das Haus ist sehr dicht

**Abwesenheit automatisch erkannt** (`physik.finde_abwesenheit`): längste Phase, in der CO₂ in
Küche und Schlafzimmer nirgends steigt (geglätteter Anstieg ≤ 5 ppm/h, mind. 48 h):
**31.07. 08:00 bis 06.08. 11:00** (147 h). Kriterium ist der Anstieg, nicht der Pegel: CO₂ klingt
nach der Abreise tagelang ab. Erster Versuch ohne Glättung brach am 03.08. ab (einzelne
+6-ppm-Rauschspitzen im Schlafzimmer) → 3-h-Glättung eingeführt.

**Fit Massenbilanz** `C(t) = C∞ + (C0 − C∞)·e^(−λt)`, λ = λ_v + λ_Rn (λ_Rn = 0,00755/h):

| Raum | λ_v aus Radon (1/h) | C∞ (Bq/m³) | Q (Bq/m³/h) | λ_v aus CO₂ (1/h) |
|---|---|---|---|---|
| Schlafzimmer | 0,024 | 404 | 12,7 | **0,025** (0,024–0,026 bei ±5 ppm Außenwert) |
| Wohnzimmer | 0,020 | 358 | 9,7 | — |
| Küche | 0,019 | 360 | 9,7 | 0,043 (0,038–0,045) |
| Büro | 0,007 | 377 | 5,6 | — |
| Technikraum / Werkstatt | ≈ 0 | — | — | nicht bestimmbar: Anstieg noch nicht gesättigt |

**Befunde:**
- Im Schlafzimmer liefern Radon-Anstieg und CO₂-Abklingen **dieselbe** Luftwechselrate — zwei
  völlig unabhängige Wege. Das bestätigt das Ein-Raum-Modell.
- Küche: CO₂ klingt doppelt so schnell ab, wie der Radonanstieg erwarten lässt. *Vermutung:*
  offene Wohnküche — CO₂ ist eine punktförmige Quelle und verteilt sich zusätzlich in den
  Wohnraum, Radon ist überall ähnlich hoch und "verdünnt" sich dabei nicht.
- λ_v ≈ 0,02/h heißt: Bei geschlossenem Haus wird alle ~50 h die Luft einmal getauscht. Übliche
  Werte für dichte Neubauten liegen bei ~0,1/h → dieses Haus ist **sehr dicht**.
- Im Alltag (gleicher Zustrom Q angenommen) ergibt sich aus dem gemessenen Mittel eine wirksame
  Luftwechselrate von **~0,21–0,28/h** — das Lüften der Bewohner senkt Radon auf etwa ein Zehntel
  des Werts, den das Haus ohne Lüften erreicht (~350–400 Bq/m³).
- Bei der Rückkehr (06.08. abends) fällt Radon im Wohnbereich innerhalb weniger Stunden von ~360
  auf unter 20 Bq/m³.

**Außenwert CO₂:** Median der letzten 24 h der Abwesenheit (Küche 408, Schlafzimmer 410 ppm),
nicht das Minimum (Küche: 391 = einzelner Rauschwert) und nicht der Literaturwert (~425 ppm
2026): Sensoren mit Selbstkalibrierung legen ihre eigene Basislinie fest.

**Lüftungsereignisse** (Radon −30 % in 2 h UND CO₂ −30 ppm, Ausgangswert ≥ 40 Bq/m³):
Schlafzimmer 148, Küche 79 in 199 Tagen; Häufung um 7 Uhr; Radon fällt im Median um 42–46 %
und erreicht den alten Wert nach 11–15 h wieder.

## 2026-11-17 — Phase 6: Prognose

### E-10: Wintermodell als Ensemble — die Heizschwelle ist aus den Daten nicht bestimmbar

**Fehler gefunden:** Die erste Gittersuche lieferte Schwellen genau am Gitterrand. Ursache: Tage
ohne Temperaturwert machten die Fehlersumme NaN, jeder Vergleich war False, und still gewann der
erste Gitterpunkt. Behoben (Tage ohne Temperatur werden ausgeschlossen, Kommentar `WICHTIG:`).

**Befund nach der Korrektur:** Für die Heizschwelle T_h zwischen 10 und 20 °C ist der
Gesamtfehler praktisch gleich (5,242 … 5,217), die Januar-Prognose fürs Wohnzimmer aber nicht
(137 … 99 Bq/m³ im Ein-Modell-Test; bei 4–6 °C sogar 228–538). Das kälteste Trainings-Tagesmittel
ist 3,2 °C, 69 % der Wintertage in Mining sind kälter — die Winterprognose ist Extrapolation.

**Entscheidung:**
1. **Ensemble** T_h ∈ {10, 12, …, 20} °C (alle gleich gut gestützt), T_k je Mitglied per
   Gittersuche; Band = Ensemble × Block-Bootstrap (Kalenderwochen) × 10 Wetterjahre (ERA5 2016–2025).
2. **Linear** in der Temperatur (Kamineffekt ∝ ΔT → Zustrom ∝ ΔT, C = Q/λ). Ein log-lineares
   Modell würde bei −10 °C explodieren.
3. Räume mit < 5 Messtagen unter 8 °C (nur **Schlafzimmer**, Messung erst ab 13.05.) werden über
   ihr Verhältnis zum Wohnzimmer abgeleitet (Median der Tagesquotienten 1,41) und auf der Seite
   als abgeleitet gekennzeichnet.
4. **Rückblick-Test** (ohne März/Oktober trainieren, diese Tage vorhersagen): Das Modell
   unterschätzt kühle Tage deutlich (Küche gemessen 87, vorhergesagt 42 Bq/m³; Wohnzimmer 60/45).
   **Folgerung für die Seite:** Die Winterprognose ist eher eine **Untergrenze** — dazu kommt,
   dass im Winter seltener gelüftet wird, was das Modell nicht kennt.

**Ergebnis** (600 Ziehungen, Median und 90 %-Band, Bq/m³):

| Raum | Jahresmittel | Jänner | P(Jahr > 100) |
|---|---|---|---|
| Schlafzimmer (abgeleitet) | 83 [69–99] | 146 [106–210] | 5 % |
| Küche | 67 [44–98] | 132 [68–231] | 4 % |
| Wohnzimmer | 59 [50–70] | 104 [76–148] | 0 % |
| Küche-Sockel | 51 [40–58] | 57 | 0 % |
| Büro | 42 [38–47] | 67 | 0 % |
| Werkstatt / Technikraum | 34 / 31 | 18 / 17 | 0 % |

Kein Raum kommt in die Nähe von 300 (P = 0 in allen Ziehungen); Wohnräume liegen im Winter
monatsweise über 100 (WHO). Klimawandel-Gedankenexperiment (+2 °C jeden Tag): Wohnräume −9 bis
−15 %, Küche-Sockel ±0, Keller-Gruppe +15/+16 %.

**Verworfen:** eine Schwelle nach kleinstem Fehler wählen (Zufall entscheidet über die Prognose);
ÖNORM-Saisonfaktoren als Gegenprobe (im Plan) — die Faktoren waren nicht verlässlich recherchierbar,
eine Gegenprobe mit unbelegten Zahlen widerspräche R-03.

### E-11: Dosis nach ICRP 137 mit UNSCEAR als Untergrenze, Risiko nach Darby 2005

**Entscheidung:** Hauptwert 6,9·10⁻⁶ mSv je Bq·h/m³ (ICRP 137, F = 0,4), Untergrenze 3,6·10⁻⁶
(UNSCEAR 2000, 9 nSv je Bq·h/m³ EEC × 0,4). Aufenthaltsprofil als Annahme 19,2 h/Tag
(= 7 000 h/a, Standardannahme), auf der Seite einstellbar. Relatives Risiko +16 % je 100 Bq/m³,
absolutes Risiko bis 75 aus der Darby-Tabelle (linear interpoliert). Alle Fundstellen in
`radon/quellen.py`, recherchiert 17.11.2026 (RnV, BMLUK, Land OÖ, ICRPaedia, AGES).

**Ergebnis:** gemessenes Mittel (März–Okt., zeitgewichtet 48 Bq/m³) → 2,3 mSv/a (UNSCEAR 1,2);
mit prognostiziertem Jahresmittel (67 Bq/m³) → **3,2 mSv/a** (1,7) — etwa der österreichische
Durchschnitt durch Radon (~3 mSv/a, AGES). Relatives Lungenkrebsrisiko 1,11.

**Region:** Mining liegt im **Radonvorsorgegebiet** (in OÖ alle Gemeinden außer Bezirk Ried,
RnV Anlage 1 B), nicht in einem Radonschutzgebiet (diese liegen v. a. im Mühlviertel).
Bundesrechts-Server RIS war vom Rechner aus nicht erreichbar; Quelle ist die BMLUK-Seite.

### E-12: 24-h-Vorhersage — gelernte Modelle schlagen "wie jetzt" nicht

Training bis 31.08. (Ziel), Test 01.09.–13.10. (Merkmal), dazwischen h Stunden Lücke
(`modelle.zeit_split`, getestet). MAE in Bq/m³:

| | Persistenz | Tagesprofil | Ridge | Boosting | eigenes nn/ |
|---|---|---|---|---|---|
| Wohnzimmer +6 h | 13,2 | 10,3 | **10,0** | 17,1 | 15,9 |
| Wohnzimmer +24 h | **10,7** | 11,6 | **10,7** | 14,4 | 14,5 |
| Technikraum +6 h | 11,1 | **9,2** | 10,4 | 12,8 | 11,7 |
| Technikraum +24 h | 10,9 | **10,6** | 16,0 | 20,9 | 23,0 |

**Befund:** Die flexiblen Modelle (Boosting, eigenes Netz 13-16-1, tanh/linear, Mini-Batch 32,
Momentum 0,9, 60 Epochen, ~11 s) sind **schlechter** als einfache Regeln. Ursache: Sie lernen den
Sommer (inkl. Urlaub, Keller-Sommeranstieg) und werden im Herbst getestet — ein anderes Regime.
Einfache Modelle können sich nicht "verlernen". Das ist der ehrliche Befund und kommt so auf die
Seite: Für die nächsten Stunden ist "Tagesprofil × aktuelles Niveau" die beste Vorhersage;
Erkenntnis steckt im Wintermodell und in der Physik, nicht in einer Black Box.

**Verworfen:** Hyperparameter des Netzes so lange drehen, bis es gewinnt — das wäre Anpassung an
den Testzeitraum (gleiches Problem wie E-32 im NN-Projekt).

## 2026-11-17 — Phase 7/8: Seite und Prüfung

### E-13: HTML-Story mit handgeschriebenem SVG, Prüfung per Edge headless

**Entscheidung:** Muster aus dem NN-Projekt (E-23 dort): `vorlage.html` + `export_daten.py` →
`index.html` (1,2 MB, alle Ergebnisse als JSON eingebettet), keine externen Skripte oder Schriften.
Drei Diagramm-Bausteine (Linie/Punkte/Band, Balken, Heatmap) mit Hover, Tabellenansicht und
Direktbeschriftung nach DESIGN.md; 11 Kapitel als Tabs. Überschriften sind Aussagen, deren Zahlen
zur Laufzeit aus dem JSON kommen (R-03). Dosisrechner und Simulator rechnen im Browser mit
denselben Formeln wie Python; das Kapitel "Methodik" zeigt die Abweichung (Dosis bit-identisch
bzw. ~10⁻¹⁶, Simulator ~10⁻¹²) und das pytest-Ergebnis (läuft beim Export mit).

**Prüfung** (`visualisierung/pruefen.py`): jedes Kapitel in Edge headless öffnen, alle Knöpfe,
Regler und Auswahllisten bedienen, Hover simulieren, `window.onerror` auswerten; Überlauf bei
390 px Breite messen. Edge headless lässt kein Fenster unter 518 px zu (gemessen) → die Seite
läuft dafür in einem 390 px breiten iframe und meldet ihre Breite per `postMessage`.

**Gefunden und behoben:**
- Konstante `URL` für die Urlaubsdaten überdeckte die eingebaute Klasse `URL` → Quellenliste
  brach ab (umbenannt in `URLB`, Kommentar `WICHTIG:`).
- Überlauf auf 390 px: Überblick 421 px (Raumkacheln zweispaltig), Gesundheit 395 px
  (Eigenbreite der Schieberegler, Risikotabelle) → einspaltig unter 560 px, `min-width: 0`.
- Kapitel per Adresse geöffnet sprang zum Anker der `<section>` (wie NN-Projekt E-35) → nach oben.
- Heatmap-Zahlen im Dunkelmodus unlesbar (Blauskala läuft dort umgekehrt) → Schriftfarbe hängt
  vom Modus ab; Theme-Wechsel zeichnet neu.
- 24-h-Beispiel: einzelne Ausreißer des eigenen Netzes (exp eines zu großen log-Werts) drückten
  das Diagramm flach → y-Achse nach den Messwerten, Hinweis "abgeschnitten".
- Tagesmittel im Verlauf begannen um 20 Uhr (Messbeginn) statt um Mitternacht.

**Ergebnis:** 11/11 Kapitel ohne JS-Fehler, kein Überlauf bei 390 px, Sichtprüfung hell, dunkel
und Handy per Screenshot.

## 2026-11-17 — Gemeinsames Design-System

### E-14: Gestaltung "technischer Bericht" für alle INSY-Seiten, Wiederholungen gekürzt

**Anlass (User, P-02):** Das Design wirkte "zu generisch und zu sehr nach KI"; gewünscht ist ein
einheitliches, professionelles, cleanes Design, das auch für alle künftigen Projekte gilt, und
weniger unnötiger Inhalt.

**Entscheidungen des Users:** Richtung "technischer Bericht" (aus drei Vorschlägen: Bericht,
Datenjournalismus, Dashboard); kürzen nur "Wiederholungen"; umsetzen auch im NN-Projekt.

**Umsetzung:**
- Neues Verzeichnis `../design/` mit `bericht.css` (Token hell/dunkel, Kopfzeile, Abschnitte,
  Blöcke, Kennzahlen, Abbildungen, Tabellen, Bedienelemente, Status) und `DESIGN-SYSTEM.md`.
  Die Exportskripte beider Projekte setzen das CSS in die Einzeldatei ein (Platzhalter), die
  Startseite bindet es per `<link>` ein — eine Quelle für alle Seiten.
- Radon-Seite: Karten → Blöcke mit Haarlinie; Abschnitte nummeriert mit Kernaussage darunter;
  Diagrammtitel → Beschriftung "Abb. n.m" unter der Abbildung (automatisch nummeriert);
  Kennzahl-Kacheln → Kennzahlenreihe; Raumkacheln im Überblick → Tabelle mit Mini-Skala;
  Pillen/Kreis-Symbole → eckige Knöpfe, Farbquadrate, `.b-marke`.
- Gekürzt: Massenbilanz-Fits 7 → 3 Räume, Streudiagramme 6 → 2, Empfehlungen 8 → 5,
  Diagramm "seit Messende" entfernt (Werte aller Räume bleiben in den Tabellen).

**Fehler gefunden und behoben:** Der Kopfkommentar von `bericht.css` erwähnte den Platzhalter
samt Stern-Schrägstrich; das beendete den Kommentar, der Rest wurde als CSS gelesen und
verschluckte die Token → Seite in Times ohne Layout. Kommentar umformuliert, `WICHTIG:`-Hinweis
in der Datei und in DESIGN-SYSTEM.md. Außerdem wurden die Regler im Dosisrechner noch mit der
alten Klasse erzeugt (4 px Überlauf auf 390 px).

**Geprüft:** pruefen.py 11/11 Abschnitte ohne JS-Fehler, kein Überlauf bei 390 px;
Sichtprüfung hell/dunkel.

**Verworfen:** Datenjournalismus-Stil (eine lange Scroll-Seite — erzählt stärker, passt aber
schlechter zu einer Abgabe); Dashboard-Stil (Software-Oberfläche statt Bericht); Design-System
als claude.ai-Artifact (die Seiten müssen offline aus dem Repo laufen).

---

## Offene Punkte

- Commit und Push des Repo-Umbaus und des Radon-Projekts: wartet auf Freigabe des Users
  (öffentlich; Pages-Adressen der NN-Seite ändern sich, siehe E-06).
- Quarto-Dokumentation wie im NN-Projekt — nur wenn gewünscht.
- ~~Fundstellen recherchieren~~ → erledigt, `radon/quellen.py`, E-11.
