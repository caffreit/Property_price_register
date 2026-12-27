"""Build the public copy of the budget map: python -m viz.export_site OUT_DIR URL_PATH SITE_URL

Same map, but house numbers, house names and Eircodes are taken out of the address files. Someone browsing sees
"A home at Marina Village, Malahide" and its prices, not whose door it is. Use --full-addresses to keep them.
"""
import html
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

from geo.notices import NUMBER
from geo.refine import _EC
from viz.style import ROOT

SRC = ROOT / "plots/budget_map"
LIB = "https://unpkg.com/maplibre-gl@4.7.1/"
TITLE, ABOUT = "What would your budget get you?", "618,000 homes sold in Ireland since 2010, on one map. Set a budget, drag the years, and watch new estates appear."


KEEP = re.compile(r"\b(?:DUBLIN|D|BLOCK|BLK|PHASE)\W*\d+\w?\b|\b[MNRT]\d+\b", re.I)       # numbers that aren't house numbers
DOOR = re.compile(r"\b(?:APT|APTS|APARTMENT|HOUSE|UNIT|FLAT|SITE|NO|NUMBER|REAR|REAR OF|SPACES?|OTHERWISE)?\W*\b[A-Z]{0,2}\d+[A-Z]*(?:\s*[/&-]\s*\d+[A-Z]*)*\b", re.I)


def street_only(a):
    a = re.sub(r"\([^)]*\)?", " ", _EC.sub(" ", html.unescape(html.unescape(a))))
    parts = [p.strip() for p in a.split(",") if p.strip()]
    if parts and not NUMBER.match(parts[0]):
        parts = parts[1:]                                      # a house name, or a townland that says little without the rest
    out = []
    for p in parts:
        kept = KEEP.findall(p); q = DOOR.sub(" ", KEEP.sub("\0", p))
        for k in kept: q = q.replace("\0", k, 1)
        q = re.sub(r"\s+", " ", q).strip(" ,.&/-")
        if re.search(r"[A-Za-z]{2}", q): out.append(q)
    return ", ".join(out)


def main():
    out, path, site = Path(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"); full = "--full-addresses" in sys.argv
    shutil.rmtree(out / "data", ignore_errors=True); (out / "data/h").mkdir(parents=True)
    for f in ("cloud.js", "meta.js"):
        shutil.copy(SRC / "data" / f, out / "data" / f)
    for f in (SRC / "data/h").glob("*.js"):
        i, js = re.match(r"window\.__homes\((\d+),(.*)\);$", f.read_text(), re.S).groups()
        homes = json.loads(js)
        if not full:
            homes = {h: [street_only(a), "", s] for h, (a, _, s) in homes.items()}
        (out / "data/h" / f.name).write_text(f"window.__homes({i},{json.dumps(homes, separators=(',', ':'), ensure_ascii=False)});")
    for f in ("maplibre-gl.js", "maplibre-gl.css"):
        if not (out / f).exists():
            urllib.request.urlretrieve(LIB + "dist/" + f, out / f)
    t = (SRC / "index.html").read_text()
    def sub(a, b, n=1):
        nonlocal t
        assert t.count(a) == n, (a, t.count(a)); t = t.replace(a, b)
    sub(LIB + "dist/", path + "/", 2); sub("'data/", f"'{path}/data/"); sub("`data/", f"`{path}/data/"); sub('"data/', f'"{path}/data/')
    sub("<title>What would it get you?</title>", f"<title>{TITLE}</title>")
    sub('<meta name="description">', f'<meta name="description" content="{ABOUT}">\n<link rel="canonical" href="{site}{path}">\n' + "\n".join(
        f'<meta property="{k}" content="{v}">' for k, v in {"og:type": "website", "og:title": TITLE, "og:description": ABOUT, "og:url": site + path,
         "og:image": f"{site}{path}/cover.jpg", "og:image:width": 1200, "og:image:height": 630}.items()) + '\n<meta name="twitter:card" content="summary_large_image">\n<meta name="theme-color" content="#FAF7F1">\n<link rel="icon" href="/logo.png">')
    if not full:
        sub("<h2>${esc(nice(a))}</h2>", "<h2>${a?'A home at '+esc(nice(a)):'A home here'}</h2>")
    sub('<div id="tools">', '<div id="tools"><a class="tool" id="labs" href="/labs">Labs</a>')
    sub("</style>", "#labs{display:inline-flex;align-items:center;color:inherit;text-decoration:none}\n</style>")
    (out / "index.html").write_text(t)
    print(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, "MB")


if __name__ == "__main__":
    main()
