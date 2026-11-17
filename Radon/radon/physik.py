"""
physik.py -- Massenbilanz eines Raums: Luftwechsel, Radon-Zustrom, Lüftungsereignisse (Phase 4).

Modell ("ein gut durchmischter Raum", Einheiten in Klammern):

    dC/dt = Q − λ·C          mit  λ = λ_v + λ_Rn

    C    Radonkonzentration im Raum                       (Bq/m³)
    Q    Zustrom aus dem Boden, bezogen auf das Raumvolumen (Bq/(m³·h))
    λ_v  Luftwechselrate: Anteil der Raumluft, der pro Stunde gegen Außenluft getauscht wird (1/h)
    λ_Rn Zerfallskonstante von Rn-222 = ln 2 / 3,8235 d = 0,00755 /h
         (Außenluft-Radon ~5-10 Bq/m³ wird vernachlässigt -- klein gegen 300)

Bei konstantem Q und λ ist die Lösung

    C(t) = C∞ + (C0 − C∞)·e^(−λ·t),     C∞ = Q / λ     (Gleichgewicht)

Für CO₂ gilt dieselbe Gleichung, nur ohne Zerfall und ohne Quelle, wenn niemand zu Hause ist:

    C(t) − C_außen = (C0 − C_außen)·e^(−λ_v·t)

Damit liefert die Abwesenheit im August zwei UNABHÄNGIGE Schätzungen der Luftwechselrate des
geschlossenen Hauses: aus dem Anstieg des Radons und aus dem Abklingen des CO₂ (E-09).
"""

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# Zerfallskonstante Rn-222: Halbwertszeit 3,8235 Tage (Quelle: radon/quellen.py)
HALBWERTSZEIT_H = 3.8235 * 24
LAMBDA_RN = np.log(2) / HALBWERTSZEIT_H          # = 0,00755 1/h


# =============================================================================================
# Abwesenheit erkennen
# =============================================================================================

def finde_abwesenheit(co2: pd.DataFrame, max_anstieg: float = 5.0, min_stunden: int = 48):
    """Sucht die längste Phase, in der in keinem Raum CO₂ dazukommt (= niemand atmet).

    Parameter:
        co2:          DataFrame, stündliche CO₂-Werte (ppm), eine Spalte je Raum mit CO₂-Sensor.
        max_anstieg:  eine Stunde zählt als "ohne Quelle", wenn CO₂ in jedem Raum um höchstens
                      so viele ppm gegenüber der Vorstunde steigt. 5 ppm ≈ Messrauschen;
                      ein Mensch im Raum hebt CO₂ um 20-100 ppm pro Stunde.
        min_stunden:  kürzere Phasen zählen nicht (eine Nacht mit offener Tür wäre sonst "weg").

    Rückgabe:
        (start, ende) als UTC-Timestamps der längsten solchen Phase, oder None.

    WICHTIG: Kriterium ist der Anstieg, nicht der Pegel. Nach der Abreise ist CO₂ noch tagelang
    über dem Außenwert (es klingt langsam ab) -- ein Pegel-Kriterium würde die ersten Tage der
    Abwesenheit übersehen, und genau die braucht der Fit.
    """
    # Anstieg über 3 Stunden, geglättet: einzelne Rauschspitzen von +6 ppm (kommen beim
    # Schlafzimmer-Sensor vor) sollen eine tagelange Abwesenheit nicht zerschneiden.
    anstieg = co2.rolling(3, center=True, min_periods=2).mean().diff()
    ruhig = (anstieg <= max_anstieg).all(axis=1) & co2.notna().all(axis=1)
    # Läufe aufeinanderfolgender True-Stunden finden
    gruppe = (ruhig != ruhig.shift()).cumsum()
    laeufe = ruhig[ruhig].groupby(gruppe[ruhig])
    best = None
    for _, lauf in laeufe:
        if len(lauf) >= min_stunden and (best is None or len(lauf) > len(best)):
            best = lauf
    return None if best is None else (best.index[0], best.index[-1])


# =============================================================================================
# Fits
# =============================================================================================

def _aufbau(t, c0, c_inf, lam):
    """C(t) = C∞ + (C0 − C∞)·e^(−λ·t) -- Lösung der Massenbilanz bei konstantem Q und λ."""
    return c_inf + (c0 - c_inf) * np.exp(-lam * t)


def fit_radon_aufbau(c: pd.Series) -> dict:
    """Fittet den Radon-Anstieg in einem geschlossenen, unbewohnten Raum.

    Parameter:
        c: stündliches Radon (Bq/m³) im Abwesenheitsfenster, UTC-Index; Lücken erlaubt.

    Rückgabe: dict mit
        lam      λ = λ_v + λ_Rn (1/h) und Standardfehler lam_se
        lam_v    Luftwechselrate λ − λ_Rn (1/h)
        c_inf    Gleichgewichtswert C∞ (Bq/m³), c_inf_se
        q        Zustrom Q = λ·C∞ (Bq/(m³·h))
        c0       Startwert des Fits
        r2       Bestimmtheitsmaß des Fits
        kurve    [[stunde, gemessen, gefittet], ...] für die Grafik
    """
    c = c.dropna()
    t = (c.index - c.index[0]).total_seconds().to_numpy() / 3600.0
    y = c.to_numpy(dtype=float)
    # Startwerte: C0 = erster Wert, C∞ = Maximum, λ = 1/(ein Tag) -- konvergiert stabil
    p0 = [y[0], y.max(), 1 / 24]
    grenzen = ([0, 0, 1e-4], [np.inf, np.inf, 5.0])
    p, kov = curve_fit(_aufbau, t, y, p0=p0, bounds=grenzen, maxfev=20000)
    se = np.sqrt(np.diag(kov))
    fit = _aufbau(t, *p)
    r2 = 1 - np.sum((y - fit) ** 2) / np.sum((y - y.mean()) ** 2)
    c0, c_inf, lam = p
    return {
        "lam": float(lam), "lam_se": float(se[2]),
        "lam_v": float(lam - LAMBDA_RN),
        "c_inf": float(c_inf), "c_inf_se": float(se[1]),
        "q": float(lam * c_inf), "c0": float(c0), "r2": float(r2),
        "kurve": [[round(float(a), 2), round(float(b), 1), round(float(f), 1)]
                  for a, b, f in zip(t, y, fit)],
    }


def fit_co2_abklingen(co2: pd.Series, c_aussen: float) -> dict:
    """Schätzt die Luftwechselrate aus dem Abklingen von CO₂ ohne Personen.

    Parameter:
        co2:      stündliches CO₂ (ppm) ab der Abreise, UTC-Index
        c_aussen: CO₂ der Außenluft (ppm) in der Kalibrierung DIESES Sensors -- siehe E-09:
                  genommen wird der niedrigste Wert der Abwesenheit, nicht ein Literaturwert,
                  weil Sensoren mit automatischer Kalibrierung ihr Minimum selbst festlegen.

    Rückgabe: dict mit lam_v (1/h), lam_v_se, r2, n (Stunden im Fit),
              kurve [[stunde, gemessen, gefittet], ...].

    Methode: ln(C − C_außen) = ln(C0 − C_außen) − λ_v·t ist eine Gerade -> lineare Regression.
    Verwendet werden nur Stunden mit C − C_außen > 15 ppm: darunter dominiert das Messrauschen
    (±~10 ppm) und der Logarithmus würde explodieren.
    """
    d = (co2 - c_aussen).dropna()
    d = d[d > 15]
    # nur der zusammenhängende Anfang (sobald das Rauschen erreicht ist, ist Schluss)
    t = (d.index - co2.index[0]).total_seconds().to_numpy() / 3600.0
    y = np.log(d.to_numpy(dtype=float))
    A = np.vstack([np.ones_like(t), -t]).T
    koef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ koef
    n = len(t)
    s2 = float(np.sum((y - fit) ** 2) / max(n - 2, 1))
    kov = s2 * np.linalg.inv(A.T @ A)
    r2 = 1 - np.sum((y - fit) ** 2) / np.sum((y - y.mean()) ** 2)
    return {
        "lam_v": float(koef[1]), "lam_v_se": float(np.sqrt(kov[1, 1])), "r2": float(r2), "n": n,
        "c_aussen": float(c_aussen),
        "kurve": [[round(float(a), 2), round(float(np.exp(b) + c_aussen), 1),
                   round(float(np.exp(f) + c_aussen), 1)] for a, b, f in zip(t, y, fit)],
    }


# =============================================================================================
# Lüftungsereignisse
# =============================================================================================

def finde_lueftungen(radon: pd.Series, co2: pd.Series, min_abfall: float = 0.3,
                     min_radon: float = 40.0) -> pd.DataFrame:
    """Findet Stunden, in denen Radon UND CO₂ gleichzeitig deutlich fallen (= Fenster auf).

    Parameter:
        radon:      stündliches Radon (Bq/m³) eines Raums mit CO₂-Sensor
        co2:        stündliches CO₂ (ppm) desselben Raums
        min_abfall: Radon fällt innerhalb von 2 h um mindestens diesen Anteil (0,3 = 30 %)
        min_radon:  nur Ereignisse ab diesem Ausgangswert -- bei 15 Bq/m³ ist ein "Abfall um
                    30 %" Messrauschen (die Sensoren zählen in diesem Bereich nur wenige Zerfälle)

    Rückgabe: DataFrame je Ereignis: start (UTC), vorher, nachher (Bq/m³), abfall (Anteil),
              co2_abfall (ppm), erholung_h (Stunden, bis Radon wieder den Ausgangswert erreicht,
              NaN wenn nicht innerhalb von 24 h).

    Warum beide Größen: Radon allein fällt auch, wenn sich das Wetter ändert; CO₂ allein fällt
    auch, wenn alle den Raum verlassen. Fallen beide gemeinsam schnell, wurde Luft getauscht.
    Aufeinanderfolgende Treffer werden zu einem Ereignis zusammengefasst (Abstand < 3 h).
    """
    vorher = radon.shift(1)
    nach2 = radon.shift(-1)                       # Stunde danach: Fenster meist 5-30 min offen
    abfall = 1 - nach2 / vorher
    co2_ab = co2.shift(1) - co2.shift(-1)
    treffer = (abfall >= min_abfall) & (vorher >= min_radon) & (co2_ab >= 30)
    zeiten = radon.index[treffer.fillna(False).to_numpy()]

    ereignisse, letzte = [], None
    for z in zeiten:
        if letzte is not None and z - letzte < pd.Timedelta(hours=3):
            continue
        letzte = z
        v = float(vorher.loc[z])
        nn = float(nach2.loc[z])
        danach = radon.loc[z + pd.Timedelta(hours=1): z + pd.Timedelta(hours=24)]
        wieder = danach[danach >= v]
        erh = ((wieder.index[0] - z).total_seconds() / 3600) if len(wieder) else np.nan
        ereignisse.append({"start": z, "vorher": v, "nachher": nn, "abfall": 1 - nn / v,
                           "co2_abfall": float(co2_ab.loc[z]), "erholung_h": erh})
    return pd.DataFrame(ereignisse)


# =============================================================================================
# Simulation (Szenarien; dieselbe Rechnung läuft auf der Seite in JavaScript)
# =============================================================================================

def simuliere(q: np.ndarray, lam_v: np.ndarray, c0: float, dt_h: float = 1.0) -> np.ndarray:
    """Rechnet die Massenbilanz Schritt für Schritt mit veränderlichem Zustrom und Luftwechsel.

    Parameter:
        q:     Zustrom je Schritt (Bq/(m³·h)), Länge N
        lam_v: Luftwechselrate je Schritt (1/h), Länge N
        c0:    Startwert (Bq/m³)
        dt_h:  Schrittweite in Stunden

    Rückgabe: Konzentration nach jedem Schritt, Länge N.

    Je Schritt wird die exakte Lösung bei konstantem Q, λ verwendet (nicht Euler):
        C_neu = C∞ + (C − C∞)·e^(−λ·dt),  C∞ = Q/λ
    So bleibt die Rechnung auch bei λ·dt > 1 (Stoßlüften: λ_v ≈ 3/h) stabil.
    WICHTIG: Die JavaScript-Fassung auf der Seite rechnet genau so -- bei Änderung beide anpassen.
    """
    c = float(c0)
    aus = np.empty(len(q))
    for i, (qi, li) in enumerate(zip(q, lam_v)):
        lam = li + LAMBDA_RN
        c_inf = qi / lam
        c = c_inf + (c - c_inf) * np.exp(-lam * dt_h)
        aus[i] = c
    return aus
