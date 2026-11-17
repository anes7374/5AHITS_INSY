"""
modelle.py -- Prognosen: Winter/Jahresmittel, 24-h-Vorhersage, Szenarien (Phase 6, Kapitel 9).

Drei Teile:

A  Wintermodell (Tagesmittel)
   C_Tag = a + b·HGT + c·KGT          je Raum, lineare Regression
   HGT = max(0, T_h − T_außen)  "Heizgradtag"-Term: Kamineffekt bei Kälte
   KGT = max(0, T_außen − T_k)  "Kühlgradtag"-Term: Sommeranstieg (v. a. Keller-Gruppe, E-08)
   Warum linear in T und nicht logarithmisch: Der Kamineffekt erzeugt einen Unterdruck
   proportional zur Temperaturdifferenz, der Zustrom Q wächst etwa linear damit, und C = Q/λ.
   Ein exponentielles Modell würde bei −10 °C (außerhalb der Messung!) explodieren; linear ist
   die vorsichtigere Verlängerung. Die Heizschwelle T_h ist aus den Daten nicht bestimmbar
   (E-10) -> Ensemble über T_h = 10..20 °C, T_k je Mitglied per Gittersuche.
   Räume ohne kalte Messtage werden über ihr Verhältnis zum Wohnzimmer abgeleitet.
   Unsicherheit: Ensemble x Block-Bootstrap über Kalenderwochen (Nachbartage sind nicht
   unabhängig) x 10 Wetterjahre ERA5 (2016-2025) -> Band für jeden Monat und das Jahresmittel.
   Rückblick-Test: ohne die kältesten Messtage (März/Oktober) trainieren und diese vorhersagen.

B  24-h-Vorhersage (Stundenwerte), Wohnzimmer und Technikraum (je ein Raum pro Cluster)
   Persistenz · Tagesprofil · Ridge-Regression · Gradient Boosting · eigenes nn/ (NN-Projekt)
   Training bis 31.08., Test 01.09.-13.10. (zeitlich getrennt, kein Datenleck).

C  Szenarien: Parameter für den Simulator auf der Seite und Klimawandel (+1/+2 °C).
"""

import sys
import time

import numpy as np
import pandas as pd

from . import konfig as K
from . import physik as P
from .bereinigung import tagesmittel

RAEUME = list(K.RAEUME)
TRAIN_ENDE = pd.Timestamp("2026-09-01", tz=K.ZEITZONE)      # B: alles davor Training
KLIMA_JAHRE = range(2016, 2026)                             # A: volle Jahre aus ERA5


# =============================================================================================
# A -- Wintermodell
# =============================================================================================

# Schwellen-Ensemble für den Heizterm (°C). Gemessen (E-10): Zwischen 10 und 20 °C erklären alle
# Schwellen die Daten praktisch gleich gut (Fehlersumme 5,24 ... 5,22), sagen für den Januar aber
# sehr Verschiedenes voraus. Statt eine willkürlich zu wählen, rechnet die Prognose mit allen --
# die Streuung zwischen ihnen IST die Modellunsicherheit und gehört ins Band.
ENSEMBLE_TH = (10.0, 12.0, 14.0, 16.0, 18.0, 20.0)
# Mindestzahl kühler Messtage (< 8 °C), damit ein Raum ein eigenes Kältemodell bekommt.
# Räume darunter (Schlafzimmer: Messung erst ab 13.05.) werden über ihr Verhältnis zum
# Wohnzimmer abgeleitet -- sonst wäre ihr Winter reine Fantasie der Regression.
MIN_KALTE_TAGE = 5
REFERENZRAUM = "wohnzimmer"


def merkmale_tag(t: np.ndarray, t_h: float, t_k: float) -> np.ndarray:
    """Designmatrix [1, HGT, KGT] für Tagesmitteltemperaturen t (°C). Form (n, 3)."""
    t = np.asarray(t, dtype=float)
    return np.column_stack([np.ones_like(t), np.maximum(0, t_h - t), np.maximum(0, t - t_k)])


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Kleinste Quadrate y ≈ X·β, nur Zeilen ohne NaN. Rückgabe β (Länge = Spalten von X)."""
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return beta


def _fehler(D: pd.DataFrame, t_h: float, t_k: float, raeume) -> float:
    """Σ über Räume von SSE/Varianz (= Σ (1 − R²)); jeder Raum zählt gleich, egal welches Niveau."""
    X = merkmale_tag(D.w_t2m.to_numpy(), t_h, t_k)
    f = 0.0
    for r in raeume:
        y = D[r].to_numpy()
        # WICHTIG: auch Tage ohne Temperatur ausschließen -- sonst wird die Summe NaN, jeder
        # Vergleich "f < best" ist False, und still gewinnt der erste Gitterpunkt (E-10).
        ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
        res = y[ok] - X[ok] @ fit_linear(X, y)
        f += np.sum(res ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)
    return float(f)


def beste_tk(D: pd.DataFrame, t_h: float, raeume) -> float:
    """Kühlschwelle T_k (8..26 °C) mit dem kleinsten Gesamtfehler bei gegebenem T_h."""
    return float(min(np.arange(8, 27, 1.0), key=lambda t_k: _fehler(D, t_h, t_k, raeume)))


def r2_raum(D, r, t_h, t_k) -> float:
    """Bestimmtheitsmaß des Tagesmodells eines Raums."""
    X = merkmale_tag(D.w_t2m.to_numpy(), t_h, t_k)
    y = D[r].to_numpy()
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    res = y[ok] - X[ok] @ fit_linear(X, y)
    return float(1 - np.sum(res ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))


def era5_tage(era5: pd.DataFrame) -> pd.Series:
    """Tagesmittel der Außentemperatur (Ortszeit-Tage) aus den ERA5-Stundenwerten."""
    t = era5.t2m.copy()
    t.index = t.index.tz_convert(K.ZEITZONE)
    return t.resample("D").mean()


def tagesdaten(S, abwesend) -> pd.DataFrame:
    """Tagesmittel ohne Abwesenheit (Urlaub = anderes Lüften, gehört nicht ins Wettermodell)."""
    S2 = S.copy()
    S2.loc[abwesend.to_numpy(), RAEUME] = np.nan
    return tagesmittel(S2)


class Tagesmodell:
    """Ein Satz Koeffizienten für alle Räume bei festen Schwellen (ein Ensemble-Mitglied).

    direkt:      C_r(T) = β_r · [1, HGT, KGT]
    abgeleitet:  C_r(T) = k_r · C_wohnzimmer(T)   (Räume ohne kalte Messtage)
    """

    def __init__(self, D, t_h, t_k, abgeleitet, zeilen=None):
        """D: Tagesdaten; abgeleitet: Raumliste; zeilen: Positionen für den Fit (Bootstrap)."""
        self.t_h, self.t_k = t_h, t_k
        idx = np.arange(len(D)) if zeilen is None else zeilen
        X = merkmale_tag(D.w_t2m.to_numpy()[idx], t_h, t_k)
        self.beta, self.k = {}, {}
        for r in RAEUME:
            y = D[r].to_numpy()[idx]
            if r in abgeleitet:
                q = y / D[REFERENZRAUM].to_numpy()[idx]
                self.k[r] = float(np.nanmedian(q[np.isfinite(q)]))
            else:
                self.beta[r] = fit_linear(X, y)

    def vorhersage(self, t: np.ndarray) -> dict:
        """{raum: Tagesmittel (Bq/m³)} für Außentemperaturen t (°C); negativ -> 0."""
        X = merkmale_tag(t, self.t_h, self.t_k)
        p = {r: np.maximum(X @ b, 0) for r, b in self.beta.items()}
        for r, k in self.k.items():
            p[r] = k * p[REFERENZRAUM]
        return p


def _monats_jahres(p: np.ndarray, monat, jahr):
    """Monatsmittel (Jahre x 12) und Jahresmittel (Mittel der 12 Monate je Jahr)."""
    mm = pd.DataFrame({"p": p, "m": monat, "j": jahr}).pivot_table(
        index="j", columns="m", values="p", aggfunc="mean").to_numpy()
    return mm, mm.mean(axis=1)


def wintermodell(S, abwesend, era5, n_boot=300, seed=1) -> dict:
    """Teil A. Ensemble x Block-Bootstrap x 10 Wetterjahre -> Monats- und Jahresmittel je Raum."""
    D = tagesdaten(S, abwesend)
    kalt = {r: int(((D.w_t2m < 8) & D[r].notna()).sum()) for r in RAEUME}
    abgeleitet = [r for r in RAEUME if kalt[r] < MIN_KALTE_TAGE and r != REFERENZRAUM]
    direkt = [r for r in RAEUME if r not in abgeleitet]
    mitglieder = [(t_h, beste_tk(D, t_h, direkt)) for t_h in ENSEMBLE_TH]

    tage = era5_tage(era5)
    tage = tage[tage.index.year.isin(KLIMA_JAHRE)]
    t_era = tage.to_numpy()
    monat, jahr = tage.index.month.to_numpy(), tage.index.year.to_numpy()

    # Block-Bootstrap: ganze Kalenderwochen ziehen (Nachbartage sind nicht unabhängig)
    rng = np.random.default_rng(seed)
    woche = D.index.isocalendar().week.to_numpy()
    wochen = np.unique(woche)
    zeilen_je_woche = {w: np.flatnonzero(woche == w) for w in wochen}

    monate = {r: [] for r in RAEUME}
    jahre = {r: [] for r in RAEUME}
    for i in range(n_boot):
        t_h, t_k = mitglieder[i % len(mitglieder)]          # Mitglieder reihum, gleich gewichtet
        gezogen = rng.choice(wochen, size=len(wochen), replace=True)
        idx = np.concatenate([zeilen_je_woche[w] for w in gezogen])
        p = Tagesmodell(D, t_h, t_k, abgeleitet, idx).vorhersage(t_era)
        for r in RAEUME:
            mm, jm = _monats_jahres(p[r], monat, jahr)
            monate[r].append(mm)
            jahre[r].append(jm)

    # Ohne Bootstrap, je Ensemble-Mitglied: zeigt, wie viel allein die Schwellenwahl ausmacht
    je_mitglied = {}
    for t_h, t_k in mitglieder:
        p = Tagesmodell(D, t_h, t_k, abgeleitet).vorhersage(t_era)
        je_mitglied[str(int(t_h))] = {r: float(_monats_jahres(p[r], monat, jahr)[1].mean())
                                      for r in RAEUME}

    voll = Tagesmodell(D, *mitglieder[len(mitglieder) // 2], abgeleitet)
    raeume = {}
    for r in RAEUME:
        mo = np.concatenate(monate[r])
        ja = np.concatenate(jahre[r])
        raeume[r] = {
            "abgeleitet": r in abgeleitet, "kalte_tage": kalt[r], "k": voll.k.get(r),
            "r2": None if r in abgeleitet else r2_raum(D, r, *mitglieder[len(mitglieder) // 2]),
            "monat_mittel": np.median(mo, axis=0).tolist(),
            "monat_p05": np.percentile(mo, 5, axis=0).tolist(),
            "monat_p95": np.percentile(mo, 95, axis=0).tolist(),
            "jahr_mittel": float(np.median(ja)),
            "jahr_p05": float(np.percentile(ja, 5)), "jahr_p95": float(np.percentile(ja, 95)),
            "p_ueber_100": float(np.mean(ja > 100)), "p_ueber_300": float(np.mean(ja > 300)),
        }

    # --- Rückblick-Test: ohne März/Oktober trainieren, diese Tage vorhersagen ------------------
    ist_rand = (D.index.month == 3) | (D.index.month == 10)
    rand, rest = np.flatnonzero(ist_rand), np.flatnonzero(~ist_rand)
    rueck = {}
    for r in direkt:
        y = D[r].to_numpy()[rand]
        ok = ~np.isnan(y) & ~np.isnan(D.w_t2m.to_numpy()[rand])
        if ok.sum() == 0:
            continue
        vor = [Tagesmodell(D, t_h, t_k, abgeleitet, rest).vorhersage(
            D.w_t2m.to_numpy()[rand][ok])[r] for t_h, t_k in mitglieder]
        vor = np.mean(vor, axis=0)
        rueck[r] = {"mae": float(np.mean(np.abs(vor - y[ok]))),
                    "mittel_gemessen": float(np.mean(y[ok])),
                    "mittel_vorhergesagt": float(np.mean(vor)), "n": int(ok.sum())}

    L = S.tz_convert(K.ZEITZONE)
    gem = L[RAEUME].groupby(L.index.month).mean()
    gemessen = {r: [None if m not in gem.index else float(gem.loc[m, r]) for m in range(1, 13)]
                for r in RAEUME}
    klima = tage.groupby(tage.index.month).mean()
    winter_tage = tage[tage.index.month.isin([12, 1, 2])]
    return {
        "ensemble": [{"t_h": a, "t_k": b} for a, b in mitglieder],
        "jahr_je_schwelle": je_mitglied, "raeume": raeume, "gemessen_monat": gemessen,
        "klima_monat_t2m": klima.tolist(), "rueckblick": rueck,
        "training_t_min": float(D.w_t2m.min()), "training_t_max": float(D.w_t2m.max()),
        "anteil_wintertage_unter_trainingsmin": float((winter_tage < D.w_t2m.min()).mean()),
        "tage_unter_8": int((D.w_t2m < 8).sum()), "n_tage": int(D.w_t2m.notna().sum()),
        "n_boot": n_boot, "jahre": [int(j) for j in KLIMA_JAHRE], "referenzraum": REFERENZRAUM,
        "tage_daten": {"datum": [d.strftime("%Y-%m-%d") for d in D.index],
                       "t": [None if pd.isna(v) else round(float(v), 1) for v in D.w_t2m],
                       **{r: [None if pd.isna(v) else round(float(v), 1) for v in D[r]]
                          for r in RAEUME}},
    }


def _ensemble_mittel(S, abwesend, winter, t: np.ndarray) -> dict:
    """Mittel der Ensemble-Mitglieder (ohne Bootstrap) für Temperaturen t."""
    D = tagesdaten(S, abwesend)
    abgeleitet = [r for r, v in winter["raeume"].items() if v["abgeleitet"]]
    preds = [Tagesmodell(D, m["t_h"], m["t_k"], abgeleitet).vorhersage(t)
             for m in winter["ensemble"]]
    return {r: np.mean([p[r] for p in preds], axis=0) for r in RAEUME}


def nach_messende(S, abwesend, winter: dict, era5: pd.DataFrame) -> dict:
    """Geschätzte Tagesmittel vom Messende bis zum letzten ERA5-Tag (14.10.-15.11.2026)."""
    tage = era5_tage(era5)
    ende = S.index[-1].tz_convert(K.ZEITZONE).normalize()
    tage = tage[tage.index > ende].dropna()
    p = _ensemble_mittel(S, abwesend, winter, tage.to_numpy())
    return {"datum": [d.strftime("%Y-%m-%d") for d in tage.index],
            "t2m": [round(float(v), 1) for v in tage],
            **{r: np.round(p[r], 1).tolist() for r in RAEUME}}


def klimawandel(S, abwesend, winter: dict, era5: pd.DataFrame) -> dict:
    """Jahresmittel je Raum, wenn jeder Tag 2016-2025 um +1/+2 °C wärmer wäre (Ensemble-Mittel).

    Ausdrücklich ein Gedankenexperiment: gleichmäßige Erwärmung, gleiches Haus, gleiches
    Verhalten. Zeigt nur die Richtung des Temperatureffekts.
    """
    tage = era5_tage(era5)
    tage = tage[tage.index.year.isin(KLIMA_JAHRE)]
    monat, jahr = tage.index.month.to_numpy(), tage.index.year.to_numpy()
    erg = {}
    for dt in (0, 1, 2):
        p = _ensemble_mittel(S, abwesend, winter, tage.to_numpy() + dt)
        erg[str(dt)] = {r: float(_monats_jahres(p[r], monat, jahr)[1].mean()) for r in RAEUME}
    return erg


# =============================================================================================
# B -- 24-h-Vorhersage
# =============================================================================================

def _nn_import():
    """Importiert das Paket nn/ aus dem NN-Projekt (Nachbarordner).

    WICHTIG: Einziger sys.path-Eingriff im Projekt (siehe Plan). Beide Projekte liegen im selben
    Repo; nn/ wird nicht kopiert, damit es genau der getestete Code aus der NN-Abgabe bleibt.
    """
    pfad = str(K.PROJEKT.parent / "Neuronales Netz")
    if pfad not in sys.path:
        sys.path.insert(0, pfad)
    from nn import NeuralNetwork
    return NeuralNetwork


def merkmale_stunde(S: pd.DataFrame, raum: str, h: int) -> tuple[pd.DataFrame, pd.Series]:
    """Merkmale zum Zeitpunkt t und Ziel C(t+h) für einen Raum.

    Merkmale (alle zum Zeitpunkt t bekannt, außer dem Wetter -- siehe WICHTIG):
        c0, c1, c3, c24  log(1+C) jetzt, vor 1, 3, 24 h
        m24              log(1+ Mittel der letzten 24 h)
        co2              CO₂ Küche jetzt (Anwesenheit/Lüften)
        h_sin, h_cos     Uhrzeit des ZIELS (Ortszeit) als Kreis -> 23 Uhr liegt neben 0 Uhr
        we               Ziel liegt am Wochenende
        t_ziel, wind_ziel Wetter zum Zielzeitpunkt
        dp               Druckänderung von t bis t+h (hPa)
        boden            Bodentemperatur 54 cm jetzt

    WICHTIG: Das Wetter am Ziel ist hier das tatsächlich eingetretene ("perfekte
    Wettervorhersage"). In der Praxis käme es aus einer Vorhersage, die für 24 h sehr gut ist
    (Temperatur ±1-2 °C) -- die Fehler hier sind also leicht optimistisch. Steht auf der Seite.
    """
    c = np.log1p(S[raum])
    ziel_zeit = S.index + pd.Timedelta(hours=h)
    lokal = ziel_zeit.tz_convert(K.ZEITZONE)
    X = pd.DataFrame({
        "c0": c, "c1": c.shift(1), "c3": c.shift(3), "c24": c.shift(24),
        "m24": np.log1p(S[raum].rolling(24, min_periods=18).mean()),
        "co2": S.kueche_co2,
        "h_sin": np.sin(2 * np.pi * lokal.hour / 24), "h_cos": np.cos(2 * np.pi * lokal.hour / 24),
        "we": (lokal.dayofweek >= 5).astype(float),
        "t_ziel": S.w_t2m.shift(-h), "wind_ziel": S.w_wind.shift(-h),
        "dp": S.w_druck.shift(-h) - S.w_druck, "boden": S.w_boden54,
    }, index=S.index)
    y = S[raum].shift(-h)
    return X, y


def zeit_split(index: pd.DatetimeIndex, h: int, grenze: pd.Timestamp = TRAIN_ENDE):
    """Teilt Zeitpunkte t (Merkmale) mit Ziel t+h in Training und Test.

    Rückgabe: (train, test) als bool-Arrays.
      train: das ZIEL t+h liegt vor der Grenze
      test:  schon der MERKMALSZEITPUNKT t liegt ab der Grenze
    WICHTIG: Die Lücke dazwischen (t < Grenze <= t+h) gehört zu keinem Teil. Sonst läge ein
    Trainingsziel im Testzeitraum, oder ein Testbeispiel nutzte Merkmale aus der Trainingszeit,
    deren Ziel das Modell schon gesehen hat -- beides wäre ein Datenleck.
    """
    ziel = (index + pd.Timedelta(hours=h)).tz_convert(K.ZEITZONE)
    return np.asarray(ziel < grenze), np.asarray(index.tz_convert(K.ZEITZONE) >= grenze)


def kurzfrist(S: pd.DataFrame, schnell: bool = False, seed: int = 1) -> dict:
    """Teil B. Vergleicht fünf Verfahren auf dem zeitlich getrennten Testzeitraum.

    Rückgabe: {raum: {str(h): {verfahren: {"mae", "rmse"}}, "beispiel": {...}}}
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    NeuralNetwork = None if schnell else _nn_import()
    ergebnis = {}
    for raum in ["wohnzimmer", "technikraum"]:
        ergebnis[raum] = {}
        for h in (6, 24):
            X, y = merkmale_stunde(S, raum, h)
            ok = X.notna().all(axis=1) & y.notna()
            X, y = X[ok], y[ok]
            train, test = zeit_split(X.index, h)
            ziel = (X.index + pd.Timedelta(hours=h)).tz_convert(K.ZEITZONE)
            Xtr, ytr, Xte, yte = X[train], y[train], X[test], y[test]

            vorhersagen = {}
            # 1) Persistenz: in h Stunden ist es wie jetzt
            vorhersagen["persistenz"] = np.expm1(Xte.c0.to_numpy())
            # 2) Tagesprofil: Mittel der letzten 24 h x typischer Faktor der Zielstunde
            st_tr = ziel[train].hour
            faktor = (ytr / np.expm1(Xtr.m24)).groupby(st_tr).median()
            vorhersagen["tagesprofil"] = (np.expm1(Xte.m24) *
                                          faktor.reindex(ziel[test].hour).to_numpy()).to_numpy()
            # 3) Ridge und 4) Gradient Boosting auf log(1+C)
            sk = StandardScaler().fit(Xtr)
            ziel_tr = np.log1p(ytr.to_numpy())
            ridge = Ridge(alpha=1.0).fit(sk.transform(Xtr), ziel_tr)
            vorhersagen["ridge"] = np.expm1(ridge.predict(sk.transform(Xte)))
            hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                random_state=seed).fit(Xtr, ziel_tr)
            vorhersagen["boosting"] = np.expm1(hgb.predict(Xte))
            # 5) eigenes Netz aus dem NN-Projekt: 13 -> 16 (tanh) -> 1 (linear), Xavier,
            #    Mini-Batch 32 mit Momentum 0,9 (beides Erweiterungen aus der NN-Abgabe, E-24)
            if NeuralNetwork is not None:
                np.random.seed(seed)
                mu, sd = ziel_tr.mean(), ziel_tr.std()
                net = NeuralNetwork([Xtr.shape[1], 16, 1], learning_rate=0.01,
                                    activation=["tanh", "linear"], init="xavier")
                t0 = time.time()
                kosten = net.train(list(sk.transform(Xtr)), [[v] for v in (ziel_tr - mu) / sd],
                                   epochs=60, shuffle=True, batch_size=32, momentum=0.9)
                p = np.array([net.predict(x)[0] for x in sk.transform(Xte)]) * sd + mu
                vorhersagen["eigenes_nn"] = np.expm1(p)
                nn_info = {"sekunden": time.time() - t0, "kosten_start": float(kosten[0]),
                           "kosten_ende": float(kosten[-1]), "epochen": len(kosten)}
            else:
                nn_info = None

            wahr = yte.to_numpy()
            ergebnis[raum][str(h)] = {
                v: {"mae": float(np.mean(np.abs(p - wahr))),
                    "rmse": float(np.sqrt(np.mean((p - wahr) ** 2)))}
                for v, p in vorhersagen.items()}
            ergebnis[raum][str(h)]["_n_train"] = int(train.sum())
            ergebnis[raum][str(h)]["_n_test"] = int(test.sum())
            if nn_info:
                ergebnis[raum][str(h)]["_nn"] = nn_info
            if h == 24:
                # Beispiel für die Grafik: Testzeitraum, Ziel-Zeitachse, alle Verfahren
                ergebnis[raum]["beispiel"] = {
                    "start_ms": int((Xte.index[0] + pd.Timedelta(hours=h)).timestamp() * 1000),
                    "zeit_ms": [int(t.timestamp() * 1000) for t in (Xte.index + pd.Timedelta(hours=h))],
                    "wahr": np.round(wahr, 0).tolist(),
                    **{v: np.round(p, 0).tolist() for v, p in vorhersagen.items()}}
    return ergebnis


# =============================================================================================
# C -- Szenarien
# =============================================================================================

def szenario_parameter(winter: dict, urlaub: dict) -> dict:
    """Parameter für den Simulator auf der Seite (JavaScript rechnet wie physik.simuliere).

    Je Raum (nur Räume mit bestimmbarem Luftwechsel, E-09):
        c_monat     prognostiziertes Monatsmittel bei normalem Wohnen (Bq/m³), 12 Werte
        lam_alltag  wirksame Luftwechselrate im bewohnten Haus (1/h)
        lam_zu      Luftwechselrate des geschlossenen Hauses (1/h)
    Der Simulator setzt Q = C_monat·(λ_alltag + λ_Rn) -- genau der Zustrom, der bei normalem
    Lüften das prognostizierte Niveau ergibt -- und verändert dann Lüften, Abdichtung, Urlaub.
    """
    erg = {}
    for r in RAEUME:
        u = urlaub["radon"][r]
        if not u["bestimmbar"]:
            continue
        erg[r] = {"c_monat": winter["raeume"][r]["monat_mittel"],
                  "lam_alltag": u["lam_v_alltag"], "lam_zu": u["lam_v"]}

    # Referenzlauf für den Nachweis Browser <-> Python (Kapitel "Methodik"): Wohnzimmer im
    # Jänner, 3 Tage Alltag, 7 Tage Urlaub (geschlossen), 4 Tage Alltag; stündlich.
    # Die Seite rechnet dasselbe in JavaScript und zeigt die größte Abweichung.
    w = erg["wohnzimmer"]
    c_jan = w["c_monat"][0]
    q = c_jan * (w["lam_alltag"] + P.LAMBDA_RN)
    lam = np.r_[np.full(72, w["lam_alltag"]), np.full(168, w["lam_zu"]), np.full(96, w["lam_alltag"])]
    referenz = {"raum": "wohnzimmer", "monat": 1, "c0": c_jan, "q": q,
                "tage_alltag_vor": 3, "tage_urlaub": 7, "tage_alltag_nach": 4,
                "verlauf": P.simuliere(np.full(lam.size, q), lam, c_jan).tolist()}
    return {"lambda_rn": P.LAMBDA_RN, "raeume": erg, "referenz": referenz}


def kapitel(S, abwesend, era5, urlaub, schnell=False) -> dict:
    """Kapitel 9: alle Prognoseteile. schnell=True: wenig Bootstrap, ohne nn/."""
    winter = wintermodell(S, abwesend, era5, n_boot=60 if schnell else 600)
    return {
        "winter": winter,
        "nach_messende": nach_messende(S, abwesend, winter, era5),
        "klimawandel": klimawandel(S, abwesend, winter, era5),
        "kurzfrist": kurzfrist(S, schnell=schnell),
        "szenario": szenario_parameter(winter, urlaub),
    }
