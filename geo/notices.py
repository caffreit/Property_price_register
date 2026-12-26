"""Fourth pass: put numbered homes that only have a town or townland point onto their estate.

Two kinds of evidence for where an estate is:
  sales    homes at the same estate name that are already placed
  notices  building commencement notices, which name the project and give its position (National Building
           Control Office, https://data.gov.ie/dataset/bcnccc, CC BY)
A position counts only if it agrees with the Eircode area or town in the sale's address.

python -m geo.notices --fetch | --validate | (nothing: reads and rewrites geo_cache/ppr_all_geocoded_v2.parquet)
"""
from __future__ import annotations

import argparse
import re
import tempfile
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd

from .normalize import normalize_street, normalize_text, parse_ppr_address
from .refine import AMBIGUOUS, CACHE, LEVEL, OUT, SRC, Refiner, Sale, km, load_sales, squash
from .tidy import Areas, truth

URL = ("https://data.nbco.gov.ie/dataset/2704a333-874d-46f5-b3bc-3673766bf816/resource/"
       "0774e781-7af8-46da-b623-872e74cf541e/download/buildingscnscccs.csv")
FILE = CACHE / "building_notices.parquet"
TEXT = {"CN_Project_Name": "project", "CN_Building_Name": "building", "CN_Street": "street"}
NUMBER = re.compile(r"^\W*(?:(?:NO|APT|APTS|APARTMENT|FLAT|UNIT|SITE|HOUSE|NUMBER|PLOT)\b\W*(?:NO\b\W*|NUMBER\b\W*)?)*\d+[A-Z]?\b[\s,.-]*", re.I)
GENERIC = re.compile(r"^(?:BLOCK|APARTMENT|PHASE|UNIT|HOUSE TYPE|FLOOR|LEVEL|SITE)\b|\d")
ROADISH = re.compile(r"(?:ROAD|STREET|LANE|QUAY|HILL|SQUARE|BRIDGE)$")
WEAK = ["townland", "town", "none"]


def fetch(path=None):
    if path is None:
        path = tempfile.mktemp(suffix=".csv"); urllib.request.urlretrieve(URL, path)
    n = pd.read_csv(path, usecols=[*TEXT, "CN_LAT", "CN_LNG", "CN_Town", "LocalAuthority"], dtype=str, low_memory=False).drop_duplicates()
    n["lat"], n["lng"] = pd.to_numeric(n.pop("CN_LAT"), errors="coerce"), pd.to_numeric(n.pop("CN_LNG"), errors="coerce")
    n = n[n.lat.between(51.3, 55.5) & n.lng.between(-10.8, -5.9)]
    n.to_parquet(FILE, index=False); print(f"{len(n):,} notices")


def names(address: str, county: str):
    """Estate names in an address, most specific first."""
    segs = [normalize_street(NUMBER.sub("", x)) for x in parse_ppr_address(address, county)["parts"]]
    segs = [s for s in segs if s and s != county.upper()]
    out = []
    for i, s in enumerate(segs[:3]):
        q = squash(s)
        if GENERIC.search(s):
            continue
        if q in AMBIGUOUS:
            if i + 1 < len(segs): out.append((q + squash(segs[i + 1]), "own"))
        elif len(q) >= 7:
            out.append((q, "own" if i == 0 else "later"))
    return out


class Evidence:
    def __init__(self, need: set, areas: set):
        self.need = {n for n in need if n not in areas}
        self.sales, self.notices = defaultdict(list), defaultdict(list)
        n = pd.read_parquet(FILE)
        for col, src in TEXT.items():
            g = n[[col, "lat", "lng"]].dropna().round(5).drop_duplicates()
            for t, la, ln in g.itertuples(index=False, name=None):
                for piece in re.split(r"[,;()\[\]:]| - ", t):
                    w = normalize_street(piece).split()
                    for i in range(len(w)):
                        k = ""
                        for x in w[i:i + 6]:
                            k += x
                            if len(k) >= 7 and k in self.need: self.notices[k].append((la, ln, src))

    def add_sales(self, keys, county, lat, lng, level, ident):
        for ks, c, la, ln, lv, i in zip(keys, county, lat, lng, level, ident):
            for k, kind in ks[:1]:
                if k in self.need: self.sales[(k, c)].append((la, ln, lv, i))


def one_spot(p, spread):
    """The middle of the points if at least 85% sit within `spread` km of it."""
    m = np.median(p, axis=0); near = km(p[:, 0], p[:, 1], *m) <= spread
    return tuple(np.median(p[near], axis=0)) if near.mean() >= .85 else None


def place(E: Evidence, A: Areas, r: Refiner, s: Sale, segs, ks, ident, sales=True):
    ok = {}
    towns = [x for g in segs[1:] for x in A.named(g, s.county) if not x[3]]             # some Eircode areas are 30 km wide, so a named town must fit too
    def agree(p):
        q = tuple(np.round(p, 3))
        if q not in ok: ok[q] = A.agrees(r, s, segs, *p) is True and (not towns or any(km(*p, x[0], x[1]) <= 6 for x in towns))
        return ok[q]
    for k, kind in ks:
        if kind == "later" and ROADISH.search(k):      # "Eglinton Place, Eglinton Road": the road is only nearby
            continue
        x = [v for v in E.sales.get((k, s.county), ()) if v[3] != ident] if sales and kind == "own" else []
        n = E.notices.get(k, ())
        for tier, pts, least in (("sales", [v for v in x if v[2] in ("house", "neighbour")], 2),
                                 ("notice", n, 1),
                                 ("sales_street", [v for v in x if v[2] in ("street", "estate") and not re.search(r"(?:ROAD|STREET|LANE|AVENUE)$", k)], 3)):
            p = np.array([v[:2] for v in pts if agree(v[:2])])
            if len(p) >= least and (m := one_spot(p, .6)): return *m, f"{tier}/{kind}", k
    return None


def run(d: pd.DataFrame, target: np.ndarray, use_sales=True):
    """Results for the target rows (bool mask), as a frame indexed like d."""
    u, emap = load_sales(d)
    keep = target | d.geo_level.isin(["house", "neighbour", "street", "estate"]).to_numpy()
    memo = {}
    def nm(a, c):
        if (a, c) not in memo: memo[(a, c)] = names(a, c)
        return memo[(a, c)]
    keys = pd.Series([nm(a, c) if k else [] for a, c, k in zip(u.Address, u.County, keep)], index=d.index)
    t = u[target]; first = ~t.duplicated(["Address", "County", "ec"]).to_numpy(); t1 = t[first]
    sales = [Sale(a, c, e, emap.get(e)) for a, c, e in zip(t1.Address, t1.County, t1.ec)]
    segs = [[normalize_street(x) for x in parse_ppr_address(a, c)["parts"]] for a, c in zip(t1.Address, t1.County)]
    r = Refiner(sales, sources=()); A = Areas()
    E = Evidence({k for ks in keys[target] for k, _ in ks}, r.areas)
    g = keep & d.geo_level.isin(["house", "neighbour", "street", "estate"]).to_numpy() & d.lat.notna().to_numpy()
    E.add_sales(keys[g], d.County[g], d.lat[g], d.lng[g], d.geo_level[g], u.k[g])
    res = {}
    for a, c, e, k, s, sg in zip(t1.Address, t1.County, t1.ec, t1.k, sales, segs):
        x = place(E, A, r, s, sg, nm(a, c), k, use_sales)
        if x: res[(a, c, e)] = x
    hit = [res.get(q) for q in zip(t.Address, t.County, t.ec)]
    return pd.DataFrame([h or (np.nan, np.nan, None, None) for h in hit], columns=["lat", "lng", "how", "label"], index=t.index).dropna(subset=["how"])


def numbered(d):
    return d.Address.fillna("").str.match(NUMBER).to_numpy()


def show(m, how):
    g = m.groupby(how); print(pd.DataFrame({"n": g.size(), "median m": g.median(), "p90": g.quantile(.9), "<300m": g.apply(lambda x: (x < 300).mean()),
                                         ">1km": g.apply(lambda x: (x > 1000).mean()), ">5km": g.apply(lambda x: (x > 5000).mean())}).round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fetch", nargs="?", const=""); ap.add_argument("--validate", action="store_true"); a = ap.parse_args()
    if a.fetch is not None:
        return fetch(a.fetch or None)
    d = pd.read_parquet(OUT)
    if a.validate:
        p1 = pd.read_parquet(SRC, columns=["geo_precision", "Address"]); assert (p1.Address.fillna("") == d.Address.fillna("")).all()
        T = truth(); u, _ = load_sales(d); t = u.ec.map(T.tla); tn = u.ec.map(T.tln)
        was_weak = p1.geo_precision.map(LEVEL).isin(WEAK).to_numpy()
        hard = numbered(d) & t.notna().to_numpy() & was_weak
        easy = numbered(d) & t.notna().to_numpy() & ~was_weak; easy[np.flatnonzero(easy)[np.random.default_rng(0).permutation(easy.sum())[15000:]]] = False
        for title, m, us in (("Homes the first pass could not place", hard, True), ("A sample of the rest", easy, True), ("The same, notices only", easy | hard, False)):
            x = run(d, m, us); e = pd.Series(km(x.lat, x.lng, t[x.index], tn[x.index]) * 1000, index=x.index)
            w = e[e > 1000].head(12); print(pd.DataFrame({"a": d.Address[w.index], "c": d.County[w.index], "ec": u.ec[w.index], "how": x.how[w.index], "label": x.label[w.index], "km": (w / 1000).round(1)}).to_string()) if m is hard else None
            print(f"\n{title}: {m.sum():,} tested, {len(x):,} placed"); show(e, x.how); show(e, pd.Series("all", index=e.index))
        return
    if (d.geo_source == "notices_v4").any():
        raise SystemExit("Already applied.")
    m = numbered(d) & d.geo_level.isin(WEAK).to_numpy(); x = run(d, m); print(f"{m.sum():,} rough numbered homes, {len(x):,} placed"); print(x.how.value_counts().to_string())
    before = d.geo_level.value_counts()
    d.loc[x.index, ["lat", "lng"]] = x[["lat", "lng"]]; d.loc[x.index, "matched_label"] = x.label
    d.loc[x.index, "geo_precision"] = np.where(x.how.str.startswith("notice"), "notice_v4", "sibling_v4"); d.loc[x.index, "geo_level"] = "estate"; d.loc[x.index, "geo_source"] = "notices_v4"
    d.to_parquet(OUT, index=False); print(pd.DataFrame({"before": before, "after": d.geo_level.value_counts()}).to_string())


if __name__ == "__main__":
    main()
