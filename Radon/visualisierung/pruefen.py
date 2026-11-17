"""
pruefen.py -- öffnet jedes Kapitel von index.html in Edge headless, bedient es und meldet
JavaScript-Fehler; optional Screenshots (Phase 8, Verifikation laut Plan).

Ausführen (im Ordner Radon/, nach export_daten.py):
    py -3.14 visualisierung/pruefen.py                    nur Fehlerprüfung
    py -3.14 visualisierung/pruefen.py --bilder ORDNER     zusätzlich Screenshots hell/dunkel/Handy

Ablauf je Kapitel: Kopie der Seite mit zwei eingeschobenen Skripten --
  vorne:  window.onerror sammelt jeden Fehler (auch aus Event-Handlern)
  hinten: nach dem Laden alle Knöpfe einmal klicken (Tabellen, Umschalter), alle Regler und
          Auswahllisten einmal ändern, Hover auf jedes Diagramm simulieren
und dann `--dump-dom`: Die gesammelten Fehler stehen im Attribut data-fehler von <body>.
Exit-Code 1, wenn irgendwo ein Fehler auftrat.
"""

import argparse
import html as htmlmod
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
SEITE = HIER / "index.html"
KAPITEL = ["ueberblick", "daten", "verlauf", "rhythmus", "haus", "urlaub", "wetter",
           "gesundheit", "zukunft", "tun", "methodik"]

VORNE = """<script>window.__f=[];addEventListener('error',e=>__f.push(String(e.message)+' @'+e.lineno));
addEventListener('unhandledrejection',e=>__f.push('promise: '+e.reason));</script>"""
# Bedienen: alles einmal anklicken/ändern; Hover-Ereignisse auf alle SVGs. Danach Fehler ablegen.
HINTEN = """<script>addEventListener('load',()=>setTimeout(()=>{try{
const k=document.querySelector('section.kapitel.aktiv');
k.querySelectorAll('button').forEach(b=>{b.click();});
k.querySelectorAll('input[type=range]').forEach(r=>{r.value=r.max;r.dispatchEvent(new Event('input'));});
k.querySelectorAll('select').forEach(s=>{if(s.options.length>1){s.selectedIndex=1;s.dispatchEvent(new Event('change'));s.dispatchEvent(new Event('input'));}});
document.querySelectorAll('section.kapitel.aktiv svg.plot').forEach(svg=>{const b=svg.getBoundingClientRect();
 for(const f of [.2,.5,.8]){svg.dispatchEvent(new PointerEvent('pointermove',{clientX:b.left+b.width*f,clientY:b.top+b.height/2,bubbles:true}));}
 svg.querySelectorAll('rect').forEach((r,i)=>{if(i<40){const q=r.getBoundingClientRect();r.dispatchEvent(new PointerEvent('pointermove',{clientX:q.left+1,clientY:q.top+1,bubbles:true}));}});});
}catch(e){__f.push('Bedienung: '+e.message);}
document.body.setAttribute('data-fehler',JSON.stringify(__f));
document.body.setAttribute('data-svg',document.querySelectorAll('section.kapitel.aktiv svg').length);
const breite=innerWidth+'/'+document.documentElement.scrollWidth;
document.body.setAttribute('data-breite',breite);if(parent!==window)parent.postMessage(breite,'*');
},300));</script>"""


def edge() -> Path:
    """Pfad zu msedge.exe (Standard-Installationsorte unter Windows)."""
    for basis in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if basis and (p := Path(basis) / "Microsoft" / "Edge" / "Application" / "msedge.exe").exists():
            return p
    raise SystemExit("Microsoft Edge nicht gefunden")


def lauf(browser, datei, kapitel, *extra) -> str:
    """Startet Edge headless; Rückgabe stdout (bei --dump-dom das DOM)."""
    erg = subprocess.run([str(browser), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                          "--virtual-time-budget=10000", *extra, datei.as_uri() + f"#{kapitel}"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return erg.stdout


def rahmen(tmp, seite: Path, kapitel: str) -> Path:
    """Schreibt eine Hülle, die `seite#kapitel` in einem 390 px breiten iframe zeigt.

    Die Hülle schreibt eine per postMessage empfangene Breitenmeldung in data-breite.
    Rückgabe: Pfad der Hülle (lauf() hängt "#" + kapitel an, hier mit leerem Kapitel).
    """
    huelle = Path(tmp) / f"rahmen_{seite.stem}_{kapitel}.html"
    huelle.write_text(f"""<!doctype html><meta charset=utf-8><body style="margin:0;background:#888">
<iframe src="{seite.name}#{kapitel}" style="width:390px;height:2600px;border:0;background:#fff"></iframe>
<script>addEventListener('message',e=>document.body.setAttribute('data-breite',e.data));</script>""",
                      encoding="utf-8")
    return huelle


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bilder", type=Path, help="Ordner für Screenshots (hell, dunkel, Handy)")
    args = ap.parse_args()
    html = SEITE.read_text(encoding="utf-8")
    browser = edge()
    fehler_gesamt = 0
    with tempfile.TemporaryDirectory() as tmp:
        kopie = Path(tmp) / "pruef.html"
        kopie.write_text(html.replace("<head>", "<head>" + VORNE, 1).replace("</body>", HINTEN + "</body>"),
                         encoding="utf-8")
        for k in KAPITEL:
            dom = lauf(browser, kopie, k, "--window-size=1280,900", "--dump-dom")
            # Handybreite: Edge headless lässt kein Fenster unter ~518 px zu (gemessen). Deshalb
            # läuft die Seite in einem 390 px breiten iframe und meldet per postMessage
            # "Viewport/Seitenbreite" nach außen (file://-Seiten dürfen sich nicht direkt lesen).
            # Seitenbreite > Viewport = waagrechter Überlauf (verboten laut DESIGN.md 2).
            schmal = lauf(browser, rahmen(tmp, kopie, k), "", "--window-size=600,900", "--dump-dom")
            bm = re.search(r'data-breite="(\d+)/(\d+)"', schmal)
            if bm and int(bm.group(2)) > int(bm.group(1)):
                fehler_gesamt += 1
                print(f"{k:11s} Überlauf auf schmalem Fenster: Viewport {bm.group(1)} px, Seite {bm.group(2)} px")
            m = re.search(r'data-fehler="([^"]*)"', dom)
            svg = re.search(r'data-svg="(\d+)"', dom)
            fehler = json.loads(htmlmod.unescape(m.group(1))) if m else ["keine Rückmeldung (Seite nicht geladen?)"]
            fehler_gesamt += len(fehler)
            print(f"{k:11s} SVGs {svg.group(1) if svg else '?':>3s}  " + ("ok" if not fehler else "FEHLER: " + " | ".join(fehler)))
        if args.bilder:
            args.bilder.mkdir(parents=True, exist_ok=True)
            sauber = Path(tmp) / "bild.html"
            sauber.write_text(html, encoding="utf-8")
            for k in KAPITEL:
                for name, extra in (("hell", ["--window-size=1280,2400", "--blink-settings=preferredColorScheme=1"]),
                                    ("dunkel", ["--window-size=1280,2400", "--blink-settings=preferredColorScheme=0"])):
                    ziel = args.bilder / f"{k}_{name}.png"
                    lauf(browser, sauber, k, *extra, f"--screenshot={ziel}")
                # Handy: 390-px-iframe in einem 600 px breiten Fenster (siehe oben)
                lauf(browser, rahmen(tmp, sauber, k), "", "--window-size=600,2600",
                     "--blink-settings=preferredColorScheme=1", f"--screenshot={args.bilder / f'{k}_handy.png'}")
            print(f"Screenshots in {args.bilder}")
    print("Fehler insgesamt:", fehler_gesamt)
    return 1 if fehler_gesamt else 0


if __name__ == "__main__":
    sys.exit(main())
