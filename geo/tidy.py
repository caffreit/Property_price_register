"""Third pass: undo first-pass matches that don't stand up, and re-place those sales.

The first pass matched "3 Casino Drive, Malahide" to MALAHIDE ROAD: the town's name, plus any road that
starts with it. Those points are typically 2 km out but were labelled as street-level. Here, a point is
doubted if it came from such a loose match, if its "street" is really an area name, or if it isn't near
the Eircode area or town in the address. Doubted sales are tried again (house, then estate, using homes
already placed by other sales as extra references) and otherwise fall back to an honest area point.

python -m geo.tidy [--validate]     reads and rewrites geo_cache/ppr_all_geocoded_v2.parquet
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .normalize import normalize_street, parse_ppr_address
from .refine import _EC, CACHE, OUT, SRC, Refiner, Sale, km, load_sales, respell, squash

DOUBT_KINDS = {"street_fuzzy"}
AREA_RADIUS = {"place:city": 9, "place:town": 5.5, "admin:townland": 3}
WIDE = {"house": 1.5, "neighbour": 1.5}


def truth() -> pd.DataFrame:
    """Eircode -> point, from planning applications and OSM."""
    p = pd.read_parquet(CACHE / "planning_points.parquet", columns=["DevelopmentAddress", "DevelopmentPostcode", "lat", "lng"])
    x = (p.DevelopmentAddress + " " + p.DevelopmentPostcode.fillna("")).str.extract(_EC)
    p["ec"] = (x[0].fillna("") + x[1].fillna("")).str.upper()
    a = pd.read_parquet(CACHE / "osm_ireland/addresses.parquet", columns=["eircode_norm", "lat", "lng"]).rename(columns={"eircode_norm": "ec"})
    t = pd.concat([p.loc[p.ec != "", ["ec", "lat", "lng"]], a[a.ec.str.len() == 7]])
    g = t.groupby("ec")[["lat", "lng"]].agg(["median", "min", "max"])
    ok = ((g.lat["max"] - g.lat["min"]) < .003) & ((g.lng["max"] - g.lng["min"]) < .0045)
    return pd.DataFrame({"tla": g.lat["median"], "tln": g.lng["median"]})[ok]


class Areas:
    """Towns, villages, suburbs and townlands by name and county."""

    def __init__(self):
        p = pd.read_parquet(CACHE / "osm_ireland/places.parquet")
        p = p[~p.kind.str.startswith(("landuse:", "building:")) & (p.name_norm.str.len() >= 4)]
        self.at = defaultdict(list)
        for n, k, c, la, ln in zip(p.name_norm, p.kind, p.county, p.lat, p.lng):
            if n != str(c).upper() or k in ("place:town", "place:city"):
                self.at[(n, c)].append((la, ln, AREA_RADIUS.get(k, 3.5), k == "admin:townland"))

    def named(self, name, county):
        return self.at.get((name, county), ())

    def agrees(self, r: Refiner, s: Sale, segs, lat, lng, slack=1.0):
        """True / False, or None when the address gives nothing to check against."""
        if s.rk in r.known_rk and (s.ec or s.county == "Dublin"):
            _, nn = r.rk_tree.query([lat * 111.2, lng * 66.4], k=8)
            return bool((r.rk_arr[nn] == s.rk).any())
        towns = [x for g in segs[1:] for x in self.named(g, s.county) if not x[3]]
        spots = towns or [x for g in segs for x in self.named(g, s.county)]
        if not spots:
            return None
        return any(km(lat, lng, a, b) <= rad * slack + (2.5 if towns else 0) for a, b, rad, _ in spots)

    def place(self, r: Refiner, s: Sale, segs):
        """The smallest named area in the address that fits with the rest of it."""
        towns = [(g, x) for g in segs for x in self.named(g, s.county) if not x[3]]
        for i, g in enumerate(segs):
            c = [x for x in self.named(g, s.county) if x[3]]
            if not c or any(t == g for t, _ in towns):
                continue
            if s.rk in r.known_rk and (s.ec or s.county == "Dublin"):
                c = [x for x in c if (r.rk_arr[r.rk_tree.query([x[0] * 111.2, x[1] * 66.4], k=8)[1]] == s.rk).any()]
            elif towns:
                d = [(min(km(x[0], x[1], t[0], t[1]) for n, t in towns if n != g), x) for x in c]
                c = [min(d, key=lambda q: q[0])[1]] if min(d, key=lambda q: q[0])[0] <= 12 else [] if d else []
            la, ln = [x[0] for x in c], [x[1] for x in c]
            if c and km(la, ln, np.mean(la), np.mean(ln)).max() < 2.5:
                return float(np.mean(la)), float(np.mean(ln)), "townland_centroid", g
        for g, _ in towns:
            c = [x for n, x in towns if n == g]
            if s.rk in r.known_rk and (s.ec or s.county == "Dublin"):
                c = [x for x in c if (r.rk_arr[r.rk_tree.query([x[0] * 111.2, x[1] * 66.4], k=30)[1]] == s.rk).any()]
            la, ln = [x[0] for x in c], [x[1] for x in c]
            if c and km(la, ln, np.mean(la), np.mean(ln)).max() < 3:
                return float(np.mean(la)), float(np.mean(ln)), "locality_centroid", g
        return None


def variants(s: Sale, segs):
    """"Malahide Marina Village, Malahide" is also "Marina Village"."""
    towns = {squash(x) for x in segs[1:]} | {squash(x) for x in s.locs}
    towns = {t for t in towns if len(t) >= 5}
    cut = lambda st: next((st[len(t):] for t in towns if st.startswith(t) and len(st) - len(t) >= 7), None)
    for n, st in list(s.nums):
        if (v := cut(st)): s.nums.append((n, v))
    for st in list(s.streets):
        if (v := cut(st)) and v not in s.streets: s.streets.append(v)


def add_placed_homes(r: Refiner, sales, lat, lng):
    """Homes already placed at house level become references for the rest of their estate."""
    la, ln, ct, sr = list(r.lat), list(r.lng), list(r.cty), list(r.src)
    for s, a, b in zip(sales, lat, lng):
        for n, st in dict.fromkeys(s.nums):
            r.by_street[st].append((len(la), int(re.match(r"\d+", n).group())))
        la.append(a); ln.append(b); ct.append(s.county); sr.append("sale")
    r.lat, r.lng, r.cty, r.src = np.array(la), np.array(ln), np.array(ct), np.array(sr)


LEVEL_OF = {"planning_eircode": "house", "planning_address": "house", "osm_address_v2": "house", "planning_housename": "neighbour",
            "neighbour_v2": "neighbour", "estate_v2": "estate", "townland_centroid": "townland", "locality_centroid": "town"}


# Estates missing from OpenStreetMap whose name also belongs to a mapped estate elsewhere: (county, address pattern, lat, lng, label)
BY_HAND = [("Wicklow", r"(?=.*(?:MIZEN|MIZZEN|TUSKAR|FASTNET|ARKLOW))(?=.*MARIN[AE])", 52.7965, -6.1466, "ARKLOW MARINA VILLAGE")]


def by_hand(d: pd.DataFrame) -> pd.DataFrame:
    for county, pat, la, ln, label in BY_HAND:
        m = (d.County == county) & d.Address.str.upper().str.contains(pat, na=False) & (d.geo_level != "house")
        d.loc[m, ["lat", "lng"]] = la, ln
        d.loc[m, ["geo_precision", "geo_level", "matched_label", "geo_source"]] = "estate_v2", "estate", label, "tidy_v3"
        print(f"by hand: {label} {m.sum()}")
    return d


def run(d: pd.DataFrame, hide=None):
    """hide: Eircodes whose own records must not be used (for testing)."""
    u, emap = load_sales(d)
    keys = pd.Series(list(zip(u.Address, u.County, u.ec)), index=d.index)
    first = ~keys.duplicated().to_numpy()
    q = d[first]; uq = u[first]
    sales = [Sale(a, c, e, emap.get(e)) for a, c, e in zip(uq.Address, uq.County, uq.ec)]
    segs = [[normalize_street(x) for x in parse_ppr_address(a, c)["parts"]] for a, c in zip(uq.Address, uq.County)]
    for s, g in zip(sales, segs):
        variants(s, g)
    print("respelled", respell(sales)); r = Refiner(sales); A = Areas()
    lv = q.geo_level.to_numpy(); prec = q.geo_precision.to_numpy(); lab = q.matched_label.fillna("").to_numpy()
    lat, lng = q.lat.to_numpy(float), q.lng.to_numpy(float)
    hidden = uq.ec.isin(hide).to_numpy() if hide is not None else np.zeros(len(q), bool)
    ref = (lv == "house") & ~hidden
    ok = np.array([A.agrees(r, s, g, a, b) if h else None for s, g, a, b, h in zip(sales, segs, lat, lng, ref)], dtype=object)
    ref &= ok != False                                                              # noqa: E712 (None means "can't tell")
    add_placed_homes(r, [s for s, k in zip(sales, ref) if k], lat[ref], lng[ref])

    out, why = {}, defaultdict(int)
    klist = keys[first].tolist()
    for i, (s, g) in enumerate(zip(sales, segs)):
        if lv[i] == "house" and prec[i] in ("planning_eircode", "rooftop_eircode") and not hidden[i]:
            continue
        have = lat[i] == lat[i]
        agree = A.agrees(r, s, g, lat[i], lng[i], WIDE.get(lv[i], 1.0)) if have else None
        area_name = prec[i] == "street_exact" and bool(A.named(lab[i], s.county))
        doubt = "loose match" if prec[i] in DOUBT_KINDS else "area name, not a street" if area_name else "wrong district" if agree is False else ""
        if not doubt and lv[i] in ("house", "neighbour", "street"):
            continue
        x = r.house(s, skip_ec=bool(hidden[i]))
        if x and x[2] == "planning_housename" and not doubt:
            x = None
        x = x or r.estate(s)
        if not x and doubt:
            x = A.place(r, s, g)
            if not x and prec[i] not in DOUBT_KINDS and agree is not False:
                x = (lat[i], lng[i], "townland_centroid", lab[i])                   # right area, but only an area
            if not x:
                x = (np.nan, np.nan, "unmatched", "")
        if x:
            out[klist[i]] = x; why[(doubt or "was only an area", LEVEL_OF.get(x[2], "none"))] += 1
    print(pd.Series(why).unstack(fill_value=0).to_string())
    hit = [out.get(k) for k in keys]; m = np.array([h is not None for h in hit])
    new = pd.DataFrame([h for h in hit if h], columns=["lat", "lng", "geo_precision", "matched_label"], index=d.index[m])
    d = d.copy()
    for c in new:
        d.loc[m, c] = new[c]
    d.loc[m, "geo_level"] = new.geo_precision.map(LEVEL_OF).fillna("none"); d.loc[m, "geo_source"] = "tidy_v3"
    return d


def report(d, T, title):
    u, _ = load_sales(d); e = d[["lat", "lng", "geo_level"]].assign(ec=u.ec).join(T, on="ec"); e = e[e.tla.notna()]
    e["m"] = km(e.lat, e.lng, e.tla, e.tln) * 1000; g = e.groupby("geo_level").m
    print(f"\n{title}\n" + pd.DataFrame({"n": g.size(), "median m": g.median(), "p90 m": g.quantile(.9), "<300m": g.apply(lambda x: (x < 300).mean()),
          ">1km": g.apply(lambda x: (x > 1000).mean()), ">5km": g.apply(lambda x: (x > 5000).mean())}).round(2).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--validate", action="store_true"); a = ap.parse_args()
    if a.validate:                                                                  # start from pass 1 and hide each test home's own record
        from .refine import LEVEL
        d = pd.read_parquet(SRC); d["geo_level"] = d.geo_precision.map(LEVEL); T = truth(); d.loc[d.geo_precision == "rooftop_eircode", "geo_level"] = "skip"
        u, _ = load_sales(d); test = u.ec.isin(T.index) & ~d.geo_level.isin(["house", "skip"])
        report(d[test], T, "Before"); n = run(d, hide=set(u.ec[test])); report(n[test], T, "After"); return
    d = pd.read_parquet(OUT)
    if (d.geo_source == "tidy_v3").any():
        raise SystemExit("Already tidied. Run geo.refine first to start again.")
    before = d.geo_level.value_counts(); n = by_hand(run(d)); n.to_parquet(OUT, index=False)
    print(pd.DataFrame({"before": before, "after": n.geo_level.value_counts()}).assign(pct=lambda x: (x.after / len(n) * 100).round(1)).to_string())


if __name__ == "__main__":
    main()
