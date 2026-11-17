"""
test_radon.py -- prüft die Bausteine der Auswertung an konstruierten Daten mit bekannter Lösung.

Ausführen (im Ordner Radon/):   py -3.14 -m pytest

Grundidee wie im NN-Projekt (E-13 dort): Ein Verfahren ist erst dann glaubwürdig, wenn es eine
Antwort, die man vorher hineingelegt hat, wiederfindet. Deshalb arbeiten fast alle Tests mit
synthetischen Daten, deren "wahre" Parameter bekannt sind.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from radon import dosis, konfig as K, modelle as M, physik as P, quellen as Q
from radon.bereinigung import bereinige_radon, finde_neustarts, tagesmittel


def stunden(n, start="2026-07-01"):
    """UTC-Stundenindex der Länge n."""
    return pd.date_range(start, periods=n, freq="1h", tz="UTC")


# =============================================================================================
# Bereinigung (E-05)
# =============================================================================================

def test_neustart_erkennung():
    """Großer Rücksprung = Neustart, kleiner Rücksprung (185 -> 180) nicht."""
    bz = pd.Series([170, 175, 180, 185, 180, 0, 5, 10, 300, 305, 2, 7])
    erwartet = [False, False, False, False, False, True, False, False, False, False, True, False]
    assert finde_neustarts(bz).tolist() == erwartet


def test_bereinigung_entfernt_nur_anlaufphase_und_behaelt_nullen():
    """R1: Betriebszeit < 60 min fällt weg. R2: Nullen bei laufendem Sensor bleiben, -0.0 -> 0."""
    idx = pd.date_range("2026-04-01", periods=8, freq="10min", tz="UTC")
    t = pd.DataFrame({"radon": [30.0, 0.0, 12.0, 40.0, 0.0, -0.0, 25.0, 0.0],
                      "betriebszeit": [500, 0, 10, 50, 60, 70, 80, 90]}, index=idx)
    s, bericht = bereinige_radon(t)
    assert bericht["n_anlauf"] == 3                       # Betriebszeit 0, 10, 50
    assert s.tolist() == [30.0, 0.0, 0.0, 25.0, 0.0]      # Nullen bei 60/70/90 min bleiben
    assert all(math.copysign(1, v) > 0 for v in s)         # kein -0.0 mehr
    assert len(bericht["neustarts"]) == 1


def test_tagesmittel_braucht_genug_stunden():
    """Ein Tag mit nur 10 gemessenen Stunden bekommt kein Tagesmittel (min_stunden = 18)."""
    idx = pd.date_range("2026-07-01 22:00", periods=48, freq="1h", tz="UTC")  # 00:00 Wien
    werte = np.ones(48) * 50
    werte[24 + 10:] = np.nan                                # zweiter Tag nur 10 Stunden
    d = tagesmittel(pd.DataFrame({"x": werte}, index=idx))
    assert d.x.iloc[0] == 50 and np.isnan(d.x.iloc[1])


# =============================================================================================
# Physik (E-09)
# =============================================================================================

def test_massenbilanz_fit_findet_bekannte_parameter():
    """Synthetischer Anstieg mit λ_v = 0,02/h, Q = 8 Bq/(m³·h) und Rauschen -> Fit findet beides."""
    rng = np.random.default_rng(0)
    lam = 0.02 + P.LAMBDA_RN
    c_inf = 8 / lam
    t = np.arange(150.0)
    c = c_inf + (30 - c_inf) * np.exp(-lam * t) + rng.normal(0, 8, t.size)
    f = P.fit_radon_aufbau(pd.Series(c, index=stunden(150)))
    assert f["lam_v"] == pytest.approx(0.02, abs=0.003)
    assert f["q"] == pytest.approx(8, rel=0.08)
    assert f["c_inf"] == pytest.approx(c_inf, rel=0.05)


def test_co2_abklingen_findet_luftwechsel():
    """C − C_außen = 250·e^(−0,03·t) + Rauschen -> λ_v ≈ 0,03/h."""
    rng = np.random.default_rng(1)
    t = np.arange(120.0)
    co2 = 410 + 250 * np.exp(-0.03 * t) + rng.normal(0, 3, t.size)
    f = P.fit_co2_abklingen(pd.Series(co2, index=stunden(120)), 410)
    assert f["lam_v"] == pytest.approx(0.03, abs=0.002)


def test_abwesenheit_wird_gefunden():
    """CO₂ mit Tagesgang (Menschen da), dann 4 Tage nur Abklingen, dann wieder Tagesgang."""
    n = 24 * 12
    t = np.arange(n)
    co2 = 450 + 150 * (np.sin(2 * np.pi * t / 24) > 0)      # Sprünge = jemand atmet
    weg = (t >= 24 * 4) & (t < 24 * 8)
    co2 = co2.astype(float)
    co2[weg] = 410 + 180 * np.exp(-0.03 * (t[weg] - 24 * 4))
    df = pd.DataFrame({"a": co2, "b": co2 + 20}, index=stunden(n))
    start, ende = P.finde_abwesenheit(df)
    assert abs((start - df.index[24 * 4]).total_seconds()) <= 3 * 3600
    assert abs((ende - df.index[24 * 8 - 1]).total_seconds()) <= 3 * 3600


def test_simulation_entspricht_analytischer_loesung_und_bleibt_stabil():
    """Konstante Parameter -> exakt C(t) = C∞ + (C0−C∞)e^(−λt); λ·dt = 3 (Stoßlüften) stabil."""
    n = 50
    c = P.simuliere(np.full(n, 10.0), np.full(n, 0.05), c0=20)
    lam = 0.05 + P.LAMBDA_RN
    exakt = 10 / lam + (20 - 10 / lam) * np.exp(-lam * np.arange(1, n + 1))
    assert np.allclose(c, exakt, rtol=1e-12)
    # Stoßlüften: Euler würde bei λ·dt = 3 überschwingen (negative Werte); die exakte
    # Schrittlösung nähert sich monoton dem Gleichgewicht.
    c2 = P.simuliere(np.full(5, 10.0), np.full(5, 3.0), c0=400)
    lam2 = 3 + P.LAMBDA_RN
    exakt2 = 10 / lam2 + (400 - 10 / lam2) * np.exp(-lam2 * np.arange(1, 6))
    assert np.all(np.diff(c2) < 0) and np.all(c2 > 10 / lam2)
    assert np.allclose(c2, exakt2, rtol=1e-12)


def test_lueftung_erkennt_gemeinsamen_abfall():
    """Radon und CO₂ fallen gemeinsam -> genau ein Ereignis; Radon allein fällt -> keins."""
    idx = stunden(30)
    radon = pd.Series(100.0, index=idx)
    co2 = pd.Series(800.0, index=idx)
    radon.iloc[11:] = 40                                    # Abfall um 60 %
    co2.iloc[11:] = 500
    radon.iloc[20:] = 100
    e = P.finde_lueftungen(radon, co2)
    assert len(e) == 1 and e.abfall.iloc[0] == pytest.approx(0.6)
    radon2 = radon.copy()
    radon2.iloc[25:] = 30                                   # ohne CO₂-Abfall
    assert len(P.finde_lueftungen(radon2, co2)) == 1


# =============================================================================================
# Dosis (E-11)
# =============================================================================================

def test_dosis_gegen_handrechnung():
    """100 Bq/m³, 19,18 h/Tag ≈ 7000 h/a, ICRP 137: 100 · 7000 · 6,9e-6 = 4,83 mSv."""
    d = dosis.jahresdosis({"a": 100.0}, {"a": 7000 / 365})
    assert d["gesamt"] == pytest.approx(4.83, rel=1e-9)
    assert d["mittel_gewichtet"] == pytest.approx(100)


def test_risiko_interpolation():
    """Darby-Tabelle: Stützstellen exakt, dazwischen linear, darüber linear verlängert."""
    assert dosis.absolutes_risiko(100, "raucher") == pytest.approx(11.6)
    assert dosis.absolutes_risiko(250, "nichtraucher") == pytest.approx(0.47 + 0.20 * 0.5)
    assert dosis.absolutes_risiko(700, "nichtraucher") > 0.67
    assert dosis.relatives_risiko(300) == pytest.approx(1.48)


# =============================================================================================
# Prognose (E-10)
# =============================================================================================

def test_tagesmodell_findet_koeffizienten():
    """Daten nach C = 30 + 6·max(0, 14−T) + 2·max(0, T−18) -> Fit findet genau diese Werte."""
    rng = np.random.default_rng(2)
    t = rng.uniform(0, 30, 200)
    X = M.merkmale_tag(t, 14, 18)
    y = X @ np.array([30, 6, 2]) + rng.normal(0, 1, t.size)
    beta = M.fit_linear(X, y)
    assert beta == pytest.approx([30, 6, 2], abs=0.5)


def test_zeitsplit_ohne_datenleck():
    """Kein Trainingsziel im Testzeitraum, kein Testbeispiel vor der Grenze, Lücke = h Stunden."""
    idx = pd.date_range("2026-08-25", "2026-09-05", freq="1h", tz="UTC")
    for h in (6, 24):
        train, test = M.zeit_split(idx, h)
        ziel_train = (idx[train] + pd.Timedelta(hours=h)).max()
        assert ziel_train < M.TRAIN_ENDE
        assert idx[test].min() >= M.TRAIN_ENDE
        assert not (train & test).any()
        assert (~train & ~test).sum() == h                  # genau die Übergangsstunden fehlen


# =============================================================================================
# Ergebnisse (nach `py -3.14 analyse.py`)
# =============================================================================================

@pytest.mark.skipif(not (K.ERGEBNISSE / "zukunft.json").exists(), reason="analyse.py noch nicht gelaufen")
def test_ergebnisdateien_vollstaendig():
    """Jede Kapiteldatei existiert, ist gültiges JSON und enthält alle Räume, wo nötig."""
    namen = ["daten", "kennzahlen", "verlauf", "rhythmus", "haus", "urlaub", "wetter",
             "gesundheit", "zukunft"]
    inhalt = {n: json.loads((K.ERGEBNISSE / f"{n}.json").read_text(encoding="utf-8"))
              for n in namen}
    assert set(inhalt["kennzahlen"]) == set(K.RAEUME)
    assert set(inhalt["zukunft"]["winter"]["raeume"]) == set(K.RAEUME)
    assert all(len(v) == inhalt["verlauf"]["n"] for v in inhalt["verlauf"]["serien"].values())
    assert inhalt["gesundheit"]["vergleich"]["referenzwert"] == Q.REFERENZWERT_AT
