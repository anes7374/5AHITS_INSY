"""
analyse.py -- rechnet alle Befunde und schreibt sie nach ergebnisse/*.json (Phasen 1-6).

Ausführen (im Ordner Radon/):
    py -3.14 analyse.py              alles
    py -3.14 analyse.py --schnell    ohne die langsamen Prognosemodelle (nn/, Bootstrap)

Danach schreibt `py -3.14 visualisierung/export_daten.py` die Ergebnisse in die HTML-Seite.

Jede Zahl auf der Seite stammt aus einer dieser JSON-Dateien (R-03): Die Seite rechnet nur
dort selbst, wo der Benutzer etwas einstellt (Dosisrechner, Simulator), und vergleicht diese
Rechnung im Kapitel "Methodik" mit den Python-Werten.

Ausgabe (je Kapitel eine Datei):
    kennzahlen.json  Überblick je Raum           daten.json    Datenqualität
    verlauf.json     Stundenwerte für Diagramme   rhythmus.json Tagesgang, Wochentag, Lüftungen
    haus.json        Korrelation, Zeitversatz     urlaub.json   Massenbilanz-Fits
    wetter.json      Treiber                      gesundheit.json, zukunft.json (eigene Module)
"""

import argparse
import json
import math
import sys
import time

import numpy as np
import pandas as pd

from radon import konfig as K
from radon import physik as P
from radon.bereinigung import (anteil_gemessen, bereinige_alle, ortszeit, stundentabelle,
                               tagesmittel)
from radon.laden import lade_rohdaten, teile_auf
from radon import wetter as W

RAEUME = list(K.RAEUME)                      # feste Reihenfolge = Farbreihenfolge (DESIGN.md)
WOHN = ["wohnzimmer", "kueche", "sockel", "schlafzimmer", "buero"]
KELLER = ["technikraum", "werkstatt"]        # Vermutung "Keller", siehe E-08


# =============================================================================================
# Hilfen
# =============================================================================================

def _sauber(x):
    """Macht ein Objekt JSON-tauglich: NaN/inf -> None, numpy -> Python, Timestamps -> ISO."""
    if isinstance(x, dict):
        return {str(k): _sauber(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sauber(v) for v in x]
    if isinstance(x, (pd.Timestamp,)):
        return x.isoformat()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, np.ndarray):
        return _sauber(x.tolist())
    return x


def schreibe(name: str, inhalt: dict) -> None:
    """Schreibt ergebnisse/<name>.json (kompakt, UTF-8). Seiteneffekt: Datei."""
    K.ERGEBNISSE.mkdir(exist_ok=True)
    pfad = K.ERGEBNISSE / f"{name}.json"
    pfad.write_text(json.dumps(_sauber(inhalt), ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8")
    print(f"  -> {pfad.name} ({pfad.stat().st_size / 1024:.0f} KB)")


def r1(x, n=1):
    """Rundet für die Ausgabe; NaN bleibt NaN (wird später zu null)."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def stufe(c: float) -> str:
    """Bewertung eines Radonwerts (Bq/m³) nach DESIGN.md 3.2: gut < 100 ≤ erhöht < 300 ≤ hoch."""
    if c is None or math.isnan(c):
        return "unbekannt"
    return "gut" if c < 100 else ("erhoeht" if c < 300 else "hoch")


# =============================================================================================
# Kapitel 2 -- Daten & Qualität
# =============================================================================================

def kapitel_daten(roh, geraete, berichte, S) -> dict:
    """Abdeckung je Sensor (Anteil gemessener Stunden pro Tag), Neustarts, Lücken, Bereinigung."""
    tage = {}
    lokal = S.tz_convert(K.ZEITZONE)
    spalten = RAEUME + ["kueche_co2", "schlafzimmer_co2", "w_t2m"]
    for sp in spalten:
        tage[sp] = (lokal[sp].notna().resample("D").mean()).round(2).tolist()
    datum = [d.strftime("%Y-%m-%d") for d in lokal.resample("D").mean().index]
    return {
        "zeilen": len(roh), "spalten": int(roh.shape[1]) + 2,
        "von": roh.index[0], "bis": roh.index[-1],
        "sensoren": berichte,
        "abdeckung_tage": {"datum": datum, "anteil": tage},
        "anteil_stunden": anteil_gemessen(S, spalten),
        "intervall_median_s": {rid: float(geraete["radon"][rid].index.to_series().diff()
                                          .dt.total_seconds().median()) for rid in RAEUME},
        "dezimal": {rid: bool((geraete["radon"][rid]["radon"] % 1 != 0).any()) for rid in RAEUME},
    }


# =============================================================================================
# Kapitel 1 -- Kennzahlen je Raum
# =============================================================================================

def kapitel_kennzahlen(S) -> dict:
    """Mittel, Median, Perzentile, Maximum, Anteil Stunden über 100/300 je Raum (Stundenwerte)."""
    erg = {}
    for rid in RAEUME:
        s = S[rid].dropna()
        erg[rid] = {
            "name": K.RAEUME[rid]["name"],
            "stunden": int(len(s)),
            "mittel": r1(s.mean()), "median": r1(s.median()),
            "p95": r1(s.quantile(.95)), "max": r1(s.max()),
            "max_zeit": s.idxmax(),
            "anteil_ueber_100": r1((s > 100).mean(), 3),
            "anteil_ueber_300": r1((s > 300).mean(), 3),
            "stufe_mittel": stufe(s.mean()),
        }
    return erg


# =============================================================================================
# Kapitel 3 -- Verlauf (Stundenwerte für die Zeitreihe)
# =============================================================================================

def kapitel_verlauf(S) -> dict:
    """Stundenwerte, gerundet: Radon auf 1 Bq/m³, CO₂ auf 1 ppm, Wetter auf 0,1.

    Zeit als Startpunkt (ms seit 1970, UTC) + Schritt 1 h: spart ~100 KB gegenüber Zeitstempeln.
    """
    def runde(sp, n):
        return [None if pd.isna(v) else round(float(v), n) for v in S[sp]]
    serien = {rid: runde(rid, 0) for rid in RAEUME}
    for sp in ["kueche_co2", "schlafzimmer_co2"]:
        serien[sp] = runde(sp, 0)
    for sp in ["kueche_temp", "schlafzimmer_temp", "w_t2m", "w_druck", "w_wind", "w_boden54"]:
        serien[sp] = runde(sp, 1)
    return {"start_ms": int(S.index[0].timestamp() * 1000), "schritt_ms": 3600_000,
            "n": len(S), "serien": serien}


# =============================================================================================
# Kapitel 4 -- Rhythmus
# =============================================================================================

def kapitel_rhythmus(S, abwesend) -> dict:
    """Tagesgang (Ortszeit), Wochentag, Lüftungsereignisse.

    Abwesenheitstage werden ausgeklammert: Ohne Bewohner gibt es keinen Wohnrhythmus, und die
    Werte um 350 Bq/m³ würden alle Stundenmittel nach oben ziehen.
    """
    L = S.tz_convert(K.ZEITZONE)
    L = L[~abwesend.reindex(S.index).to_numpy()]
    stunde, wtag = L.index.hour, L.index.dayofweek

    tagesgang, relativ, woche = {}, {}, {}
    for rid in RAEUME:
        s = L[rid]
        g = s.groupby(stunde)
        m, sd, n = g.mean(), g.std(), g.count()
        tagesgang[rid] = {"mittel": [r1(v) for v in m], "ki95": [r1(1.96 * a / math.sqrt(b))
                                                                 for a, b in zip(sd, n)]}
        # relativ zum eigenen Tagesmittel -> Räume mit unterschiedlichem Niveau vergleichbar
        tm = s.groupby(L.index.normalize()).transform("mean")
        relativ[rid] = [r1(v, 3) for v in (s / tm).groupby(stunde).mean()]
        woche[rid] = [r1(v) for v in s.groupby(wtag).mean()]

    # CO₂-Tagesgang als Anwesenheitsindikator
    co2_gang = {sp: [r1(v) for v in L[sp].groupby(stunde).mean()]
                for sp in ["kueche_co2", "schlafzimmer_co2"]}

    # Lüftungsereignisse in den beiden Räumen mit CO₂-Sensor
    lueftung = {}
    for rid in ["kueche", "schlafzimmer"]:
        e = P.finde_lueftungen(S[rid], S[f"{rid}_co2"])
        e = e[~e.start.isin(S.index[abwesend.to_numpy()])] if len(e) else e
        h = e.start.dt.tz_convert(K.ZEITZONE).dt.hour if len(e) else pd.Series(dtype=int)
        lueftung[rid] = {
            "anzahl": int(len(e)),
            "tage": int(L.index.normalize().nunique()),
            "je_stunde": [int((h == i).sum()) for i in range(24)],
            "abfall_median": r1(e.abfall.median(), 3) if len(e) else None,
            "vorher_median": r1(e.vorher.median()) if len(e) else None,
            "nachher_median": r1(e.nachher.median()) if len(e) else None,
            "erholung_median_h": r1(e.erholung_h.median()) if len(e) else None,
            "ereignisse": [[z.isoformat(), r1(v, 0), r1(n, 0), r1(c, 0)] for z, v, n, c in
                           zip(e.start, e.vorher, e.nachher, e.co2_abfall)] if len(e) else [],
        }

    # Kennzahlen für die Überschrift: Stunde des Maximums/Minimums (Mittel der Wohnräume)
    wohn = pd.DataFrame({rid: tagesgang[rid]["mittel"] for rid in WOHN})
    wohn_rel = pd.DataFrame({rid: relativ[rid] for rid in WOHN}).mean(axis=1)
    return {
        "tagesgang": tagesgang, "relativ": relativ, "wochentag": woche, "co2_tagesgang": co2_gang,
        "lueftung": lueftung,
        "wohn_max_stunde": int(wohn.mean(axis=1).idxmax()),
        "wohn_min_stunde": int(wohn.mean(axis=1).idxmin()),
        "wohn_rel_max": r1(wohn_rel.max(), 3), "wohn_rel_min": r1(wohn_rel.min(), 3),
    }


# =============================================================================================
# Kapitel 5 -- Das Haus als System
# =============================================================================================

def kapitel_haus(S, abwesend) -> dict:
    """Korrelationsmatrix, Zeitversatz zwischen Räumen, Sockel-Verhältnis."""
    X = S[RAEUME]
    korr = X.corr()

    # Zeitversatz: Korrelation der kurzfristigen Schwankungen (Wert minus 48-h-Mittel), damit
    # die gemeinsame langsame Saison nicht alles auf Versatz 0 zieht. Positiver Versatz bei
    # (a, b) heißt: b folgt a um so viele Stunden.
    hp = X - X.rolling(48, center=True, min_periods=24).mean()
    versatz = {}
    for a in RAEUME:
        for b in RAEUME:
            if a >= b:
                continue
            werte = {k: hp[a].corr(hp[b].shift(-k)) for k in range(-6, 7)}
            k_best = max(werte, key=lambda k: -1 if pd.isna(werte[k]) else werte[k])
            versatz[f"{a}|{b}"] = {"stunden": int(k_best), "r": r1(werte[k_best], 3),
                                   "r0": r1(werte[0], 3)}

    # Sockel / Küche je Tag (zeigt, ob der Faktor stabil ist oder vom Wetter abhängt)
    D = tagesmittel(S)
    q = (D.sockel / D.kueche).dropna()
    vh = (S.sockel / S.kueche).replace([np.inf, -np.inf], np.nan).dropna()

    # Mittel je Cluster: Wohnbereich gegen Keller-Gruppe
    cl_wohn = X[["wohnzimmer", "kueche", "schlafzimmer", "buero"]].mean(axis=1)
    cl_keller = X[KELLER].mean(axis=1)
    return {
        "korrelation": [[r1(korr.loc[a, b], 3) for b in RAEUME] for a in RAEUME],
        "versatz": versatz,
        "sockel_kueche_median": r1(vh.median(), 2),
        "sockel_kueche_tage": {"datum": [d.strftime("%Y-%m-%d") for d in q.index],
                               "wert": [r1(v, 2) for v in q]},
        "cluster_korrelation": r1(cl_wohn.corr(cl_keller), 3),
        "korr_wohn_min": r1(min(korr.loc[a, b] for a in ["wohnzimmer", "kueche", "schlafzimmer",
                                                          "buero"]
                                for b in ["wohnzimmer", "kueche", "schlafzimmer", "buero"]
                                if a != b), 2),
        "korr_keller": r1(korr.loc["technikraum", "werkstatt"], 3),
    }


# =============================================================================================
# Kapitel 6 -- Urlaubsexperiment
# =============================================================================================

def kapitel_urlaub(S) -> tuple[dict, pd.Series]:
    """Erkennt die Abwesenheit, fittet Radon-Anstieg und CO₂-Abklingen, vergleicht mit Alltag.

    Rückgabe: (ergebnis, abwesend) -- abwesend = bool-Series je Stunde (für andere Kapitel).
    """
    start, ende = P.finde_abwesenheit(S[["kueche_co2", "schlafzimmer_co2"]])
    w = S.loc[start:ende]
    abwesend = pd.Series((S.index >= start) & (S.index <= ende), index=S.index)

    radon = {}
    for rid in RAEUME:
        f = P.fit_radon_aufbau(w[rid])
        # Ein Fit ist nur aussagekräftig, wenn der Anstieg sichtbar abflacht (Sättigung):
        # sonst ist λ nicht bestimmbar (Standardfehler in der Größenordnung von λ selbst).
        f["bestimmbar"] = bool(f["lam_v"] > 0 and f["lam_se"] < 0.5 * f["lam"])
        # Alltag zum Vergleich: mittleres Radon außerhalb der Abwesenheit. Aus Q (Zustrom im
        # Urlaub) und diesem Mittel folgt die "wirksame" Luftwechselrate im bewohnten Haus:
        # λ_alltag = Q / C_alltag − λ_Rn  (Annahme: Q im Alltag ähnlich wie im Urlaub).
        alltag = float(S.loc[~abwesend, rid].mean())
        f["alltag_mittel"] = alltag
        f["lam_v_alltag"] = (f["q"] / alltag - P.LAMBDA_RN) if f["bestimmbar"] else None
        radon[rid] = f

    co2 = {}
    for rid in ["kueche", "schlafzimmer"]:
        c = w[f"{rid}_co2"]
        # Außenwert in der Kalibrierung dieses Sensors: Median der letzten 24 h der Abwesenheit
        # (dann ist das CO₂ der Bewohner längst abgeklungen). Das Minimum wäre ein einzelner
        # Rauschwert (Küche: 391 ppm, während der Median bei ~408 liegt).
        aussen = float(c.iloc[-24:].median())
        f = P.fit_co2_abklingen(c, aussen)
        # Empfindlichkeit: wie stark hängt λ_v am angenommenen Außenwert? (±5 ppm)
        f["lam_v_aussen_m5"] = P.fit_co2_abklingen(c, aussen - 5)["lam_v"]
        f["lam_v_aussen_p5"] = P.fit_co2_abklingen(c, aussen + 5)["lam_v"]
        co2[rid] = f

    # Rückkehr: wie schnell fällt Radon, als gelüftet wird? (6 h nach Ende der Abwesenheit)
    nach = S.loc[ende: ende + pd.Timedelta(hours=18), WOHN]
    rueckkehr = {rid: [r1(v, 0) for v in nach[rid]] for rid in WOHN}

    return {
        "start": start, "ende": ende, "stunden": int(len(w)),
        "radon": radon, "co2": co2, "rueckkehr": rueckkehr,
        "rueckkehr_start": ende, "lambda_rn": P.LAMBDA_RN,
    }, abwesend


# =============================================================================================
# Kapitel 7 -- Wetter & Umwelt
# =============================================================================================

def kapitel_wetter(S, abwesend) -> dict:
    """Zusammenhang der Tagesmittel mit Außentemperatur, Wind, Druck(-änderung), Boden.

    Ohne Abwesenheitstage (dort dominiert das fehlende Lüften, nicht das Wetter).
    """
    S2 = S.copy()
    S2.loc[abwesend.to_numpy(), RAEUME] = np.nan
    D = tagesmittel(S2)
    # Druckänderung über den Tag (hPa): fallender Druck saugt Bodenluft an (bekannter Effekt)
    lokal = S.tz_convert(K.ZEITZONE)
    D["w_dp"] = lokal.w_druck.resample("D").last() - lokal.w_druck.resample("D").first()
    treiber = ["w_t2m", "w_wind", "w_druck", "w_dp", "w_boden54"]

    spear = {rid: {t: r1(D[rid].corr(D[t], method="spearman"), 3) for t in treiber}
             for rid in RAEUME}

    grenzen = [-10, 5, 10, 15, 20, 25, 40]
    klassen = pd.cut(D.w_t2m, grenzen)
    tab = D.groupby(klassen, observed=False)[RAEUME].mean()
    n = D.groupby(klassen, observed=False).size()

    punkte = {"datum": [d.strftime("%Y-%m-%d") for d in D.index],
              **{sp: [r1(v, 1) for v in D[sp]] for sp in RAEUME + treiber}}

    # Stündlich: Druckänderung über 6 h gegen Radonänderung über 6 h (Wohnräume gemittelt)
    wohn = S2[WOHN].mean(axis=1)
    dp6 = S.w_druck.diff(6)
    dc6 = wohn.diff(6)
    r_druck = dp6.corr(dc6)

    return {
        "spearman": spear, "treiber": treiber,
        "klassen": {"grenzen": grenzen, "n": [int(v) for v in n],
                    "mittel": {rid: [r1(v) for v in tab[rid]] for rid in RAEUME}},
        "tage": punkte,
        "r_druckaenderung_6h": r1(r_druck, 3),
    }


# =============================================================================================
# Hauptprogramm
# =============================================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--schnell", action="store_true", help="ohne langsame Prognosemodelle")
    args = ap.parse_args()
    t0 = time.time()

    print("Phase 1: laden und bereinigen")
    roh = lade_rohdaten()
    geraete = teile_auf(roh)
    radon, berichte = bereinige_alle(geraete)
    S = stundentabelle(radon, geraete)

    print("Phase 2: Wetterhistorie (Open-Meteo, Cache in daten/)")
    era5 = W.archiv()
    check = {"historical_forecast": W.herkunfts_check(geraete["wetter"], W.vergleich()),
             "era5": W.herkunfts_check(geraete["wetter"], era5)}

    print("Phase 3/4: Befunde")
    urlaub, abwesend = kapitel_urlaub(S)
    schreibe("daten", {**kapitel_daten(roh, geraete, berichte, S), "wetter_check": check})
    schreibe("kennzahlen", kapitel_kennzahlen(S))
    schreibe("verlauf", kapitel_verlauf(S))
    schreibe("rhythmus", kapitel_rhythmus(S, abwesend))
    schreibe("haus", kapitel_haus(S, abwesend))
    schreibe("urlaub", urlaub)
    schreibe("wetter", kapitel_wetter(S, abwesend))

    # Reihenfolge: erst Prognose, weil das Gesundheitskapitel das prognostizierte JAHRESmittel
    # braucht (der Referenzwert bezieht sich auf das Jahresmittel, nicht auf März-Oktober).
    print("Phase 6: Prognose" + (" (schnell)" if args.schnell else ""))
    from radon import modelle
    zukunft = modelle.kapitel(S, abwesend, era5, urlaub, schnell=args.schnell)
    schreibe("zukunft", zukunft)

    print("Phase 5: Gesundheit")
    from radon import dosis
    jahr = {r: v["jahr_mittel"] for r, v in zukunft["winter"]["raeume"].items()}
    schreibe("gesundheit", dosis.kapitel(S, jahr))

    print(f"fertig in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
