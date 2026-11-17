"""
dosis.py -- Strahlendosis und Lungenkrebsrisiko aus Radonkonzentration (Phase 5, Kapitel 8).

Rechenweg (alle Faktoren mit Quelle in radon/quellen.py):

    Dosis (mSv/a) = Σ_Raum  C_Raum (Bq/m³) · t_Raum (h/a) · k (mSv je Bq·h/m³)

    k = 6,9·10⁻⁶  nach ICRP 137 mit Gleichgewichtsfaktor F = 0,4   (Hauptwert)
    k = 3,6·10⁻⁶  nach UNSCEAR 2000 mit F = 0,4                       (Untergrenze)

    Relatives Lungenkrebsrisiko RR = 1 + 0,16 · C̄ / 100        (Darby 2005, linear, ohne Schwelle)
    C̄ = zeitgewichtetes Mittel über die Räume, in denen man sich aufhält.

    Absolutes Risiko bis 75: lineare Interpolation in der Darby-Tabelle (0/100/400 Bq/m³),
    getrennt für Nichtraucher und Raucher.

WICHTIG: Die JavaScript-Fassung auf der Seite (Dosisrechner) rechnet mit denselben Formeln und
Faktoren; das Kapitel "Methodik" vergleicht beide. Bei Änderungen beide anpassen.
"""

import numpy as np
import pandas as pd

from . import konfig as K
from . import quellen as Q

# Standard-Aufenthaltsprofil in Stunden pro Tag (Annahme, auf der Seite einstellbar).
# Summe 19,2 h/Tag = 7 000 h/Jahr, die übliche Annahme für "zu Hause" (UNSCEAR/ICRP).
# Küche-Sockel ist ein Messpunkt in Bodennähe, kein Aufenthaltsort -> 0 h.
PROFIL_STD = {"wohnzimmer": 5.0, "kueche": 2.5, "sockel": 0.0, "schlafzimmer": 8.0,
              "buero": 3.0, "technikraum": 0.2, "werkstatt": 0.5}


def jahresdosis(konz: dict, stunden_tag: dict, k: float = Q.DOSIS_ICRP137) -> dict:
    """Effektive Jahresdosis durch Radon.

    Parameter:
        konz:        {raum_id: mittlere Konzentration (Bq/m³)}
        stunden_tag: {raum_id: Aufenthalt (h/Tag)}
        k:           Dosiskoeffizient (mSv je Bq·h/m³), F bereits enthalten

    Rückgabe: {"gesamt": mSv/a, "je_raum": {raum_id: mSv/a}, "mittel_gewichtet": Bq/m³,
               "stunden_jahr": h/a}
    """
    je_raum = {r: konz[r] * stunden_tag.get(r, 0) * 365 * k for r in konz}
    h = sum(stunden_tag.get(r, 0) for r in konz)
    gew = sum(konz[r] * stunden_tag.get(r, 0) for r in konz) / h if h else float("nan")
    return {"gesamt": sum(je_raum.values()), "je_raum": je_raum,
            "mittel_gewichtet": gew, "stunden_jahr": h * 365}


def relatives_risiko(c: float, je_100: float = Q.RR_JE_100) -> float:
    """RR = 1 + je_100 · C/100 (Darby 2005). c in Bq/m³ (langjähriges Mittel)."""
    return 1 + je_100 * c / 100


def absolutes_risiko(c: float, gruppe: str) -> float:
    """Kumulatives Lungenkrebsrisiko bis 75 Jahre in Prozent, linear interpoliert (Darby 2005).

    Parameter:
        c:      langjähriges Mittel (Bq/m³); über 400 wird linear verlängert (Darby: linear)
        gruppe: "nichtraucher" oder "raucher"
    """
    t = Q.ABS_RISIKO_75[gruppe]
    x = np.array(sorted(t))
    y = np.array([t[v] for v in x])
    if c <= x[-1]:
        return float(np.interp(c, x, y))
    steigung = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return float(y[-1] + steigung * (c - x[-1]))


def kapitel(S: pd.DataFrame, jahresmittel: dict | None = None) -> dict:
    """Kapitel 8: Dosis und Risiko für die gemessenen Mittel und (falls da) die Jahresprognose.

    Parameter:
        S:            Stundentabelle
        jahresmittel: {raum_id: prognostiziertes Jahresmittel} aus modelle.kapitel, oder None

    Rückgabe: dict für gesundheit.json (Faktoren, Profil, Ergebnisse, Vergleichswerte, Quellen).
    """
    gemessen = {r: float(S[r].mean()) for r in K.RAEUME}

    def auswertung(konz):
        d = jahresdosis(konz, PROFIL_STD)
        d_unscear = jahresdosis(konz, PROFIL_STD, Q.DOSIS_UNSCEAR)
        c = d["mittel_gewichtet"]
        return {
            "dosis_msv": d["gesamt"], "dosis_unscear_msv": d_unscear["gesamt"],
            "je_raum_msv": d["je_raum"], "mittel_gewichtet": c,
            "rr": relatives_risiko(c),
            "rr_ki": [relatives_risiko(c, Q.RR_JE_100_KI[0]), relatives_risiko(c, Q.RR_JE_100_KI[1])],
            "abs_nichtraucher": absolutes_risiko(c, "nichtraucher"),
            "abs_raucher": absolutes_risiko(c, "raucher"),
        }

    erg = {
        "faktoren": {"icrp137": Q.DOSIS_ICRP137, "unscear": Q.DOSIS_UNSCEAR,
                     "f": Q.GLEICHGEWICHTSFAKTOR, "rr_je_100": Q.RR_JE_100,
                     "rr_je_100_ki": Q.RR_JE_100_KI, "abs_risiko_75": Q.ABS_RISIKO_75},
        "profil": PROFIL_STD,
        "gemessen": {"konz": gemessen, **auswertung(gemessen)},
        "vergleich": {"radon_at_msv": Q.RADON_DOSIS_AT_MSV,
                      "referenzwert": Q.REFERENZWERT_AT, "who": Q.WHO_EMPFEHLUNG,
                      "dosis_bei_300": 300 * Q.AUFENTHALT_ZUHAUSE_H * Q.DOSIS_ICRP137,
                      "dosis_bei_100": 100 * Q.AUFENTHALT_ZUHAUSE_H * Q.DOSIS_ICRP137,
                      "lungenkrebs_at": Q.LUNGENKREBS_AT_RADON},
        "region": Q.REGION, "messung": Q.MESSUNG_OOE,
        "foerder_schwelle": Q.FOERDER_SCHWELLE_OOE,
        "quellen": Q.QUELLEN,
    }
    if jahresmittel:
        erg["jahr"] = {"konz": jahresmittel, **auswertung(jahresmittel)}
    return erg
