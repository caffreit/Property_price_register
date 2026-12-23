"""Second geocoding pass: move sales that only have a street/townland/town point onto the actual house.

Adds the National Planning Applications register (geo_cache/planning_points.parquet, see
fetch_planning.py) to the OSM addresses as reference points, and matches on house number +
street, Eircode, or house name. Every candidate must be corroborated geographically: by the
Eircode routing key of the points around it, or by a town/townland named in the sale's address.

Reads  geo_cache/ppr_all_geocoded.parquet   (never modified)
Writes geo_cache/ppr_all_geocoded_v2.parquet with a `geo_level` column:
  house | neighbour | street | estate | townland | town | none
"""

from __future__ import annotations

import argparse
import difflib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .geocoder import _AMBIGUOUS_SUBROADS
from .normalize import normalize_eircode, normalize_street, normalize_text, parse_ppr_address

CACHE = Path(__file__).parent.parent / "geo_cache"
SRC = CACHE / "ppr_all_geocoded.parquet"
OUT = CACHE / "ppr_all_geocoded_v2.parquet"

LEVEL = {
    "rooftop_eircode": "house", "rooftop_address": "house", "rooftop_building": "estate",
    "street_interpolated": "neighbour", "street_exact": "street", "street_fuzzy": "street",
    "estate_or_place": "estate", "townland_centroid": "townland", "locality_centroid": "town",
    "routing_key_centroid": "town", "unmatched": "none",
    "planning_eircode": "house", "planning_address": "house", "osm_address_v2": "house",
    "planning_housename": "neighbour",  # name-only match: usually right, not certain
    "same_address": "house",
    "neighbour_v2": "neighbour", "estate_v2": "estate",
}
AUTHORITY_COUNTY = {"Dun Laoghaire Rathdown": "Dublin", "South Dublin": "Dublin", "Fingal": "Dublin"}

_EC = re.compile(r"\b([AC-FHKNPRTV-Y]\d[\dW])\s?([0-9AC-FHKNPRTV-Y]{4})\b", re.I)
_COUNTY = re.compile(r"\b(?:CO|COUNTY)\.?\s*[A-Z]+\s*\.?\s*$", re.I)
_PREFIX = re.compile(r"^(?:NO'?S?|NUMBER|SITE|HOUSE)\.?\s*(?=\d)", re.I)
_NUM = re.compile(r"^(\d+[A-Z]?)\b\s*(.*)$")
_GENERIC_NAME = re.compile(
    r"^(?:THE )?(?:HOUSE|COTTAGE|BUNGALOW|LODGE|FARM|FARMHOUSE|SITE|LAND|LANDS|UNIT|BLOCK|MAIN STREET|"
    r"STATION ROAD|CHURCH ROAD|MILL ROAD|APARTMENT|FLAT|REAR|FRONT|FORMER|OLD|NEW)(?: [A-Z0-9]{1,3})?$"
)
MAX_WORDS = 7
AMBIGUOUS = {n.replace(" ", "") for n in _AMBIGUOUS_SUBROADS}


def squash(s: str) -> str:
    return s.replace(" ", "")


def km(lat1, lng1, lat2, lng2):
    return np.hypot((np.asarray(lat1) - lat2) * 111.2, (np.asarray(lng1) - lng2) * 66.4)


def split_ref(address: str) -> tuple[str, list[str]]:
    """Planning/OSM address -> (house number or '', words that follow it)."""
    a = _EC.sub(" ", address)
    segs = [_COUNTY.sub(" ", s).strip(" .") for s in a.split(",")]
    segs = [s for s in segs if s]
    if not segs:
        return "", []
    segs[0] = _PREFIX.sub("", segs[0])
    # number may be its own segment: "15, Raheen Park"; or follow a name: "The Breakers, 68 Coliemore Road"
    for i, s in enumerate(segs[:2]):
        m = _NUM.match(normalize_text(s))
        if m:
            words = [normalize_street(m.group(2))] + [normalize_street(x) for x in segs[i + 1:]]
            return m.group(1).lstrip("0"), " ".join(w for w in words if w).split()
    return "", " ".join(normalize_street(s) for s in segs).split()


class Sale:
    """The parts of one PPR address that are useful for matching."""

    __slots__ = ("nums", "streets", "name", "locs", "rk", "ec", "county")

    def __init__(self, address: str, county: str, ec: str, ecaf):
        p = parse_ppr_address(address, county)
        self.county, self.ec = county, ec
        self.rk = ec[:3] or p["dublin_district"]
        cu = county.upper()
        self.nums: list[tuple[str, str]] = []
        if p["house_number"] and p["numbered_street"]:
            self.nums.append((p["house_number"], squash(p["numbered_street"])))
        self.streets = [squash(s) for s in p["street_candidates"]]
        self.locs = [x for x in p["locality_candidates"] if x != cu]
        if ecaf is not None:
            num, street, group, l1, l2, l3 = ecaf
            for s in (group, street):
                if num and s:
                    self.nums.append((num, squash(s)))
                if s:
                    self.streets.append(squash(s))
            self.locs += [x for x in (l3, l2, l1) if x and x != cu]
        # "15 The Close" exists in dozens of estates: only match it together with the estate name after it.
        def specific(st):
            if st not in AMBIGUOUS:
                return st
            later = [x for x in self.streets if x not in AMBIGUOUS]
            return st + later[0] if later else ""
        self.nums = [(n, specific(st)) for n, st in self.nums]
        self.nums = list(dict.fromkeys(n for n in self.nums if len(n[1]) >= 4))
        self.streets = list(dict.fromkeys(s for s in self.streets if len(s) >= 5 and s not in AMBIGUOUS))
        first = normalize_street(p["parts"][0]) if len(p["parts"]) > 1 else ""
        self.name = "" if (not first or re.search(r"\d", first) or _GENERIC_NAME.match(first)) else squash(first)


def respell(sales: list[Sale]) -> int:
    """Add the mapped spelling of misspelt/re-spaced street and estate names ("GRIFFIN RATH HALL" -> "GRIFFINRATH HALL")."""
    st = pd.read_parquet(CACHE / "osm_ireland/streets.parquet", columns=["street_norm", "lat", "lng", "county"])
    pl = pd.read_parquet(CACHE / "osm_ireland/places.parquet")
    res = pl.kind.str.startswith(("landuse:", "building:")) | pl.kind.eq("place:neighbourhood")
    voc = pd.concat([st, pl.loc[res, ["street_norm", "lat", "lng", "county"]]], ignore_index=True)
    voc["key"] = voc.street_norm.map(squash)
    voc = voc[voc.key.str.len() >= 7]
    xy = cKDTree(np.c_[voc.lat * 111.2, voc.lng * 66.4])
    keys, cty = voc.key.to_numpy(), voc.county.to_numpy()
    have = set(keys)
    hubs = defaultdict(list)
    for n, k, la, ln, c in zip(pl.name_norm, pl.kind, pl.lat, pl.lng, pl.county):
        if k in ("place:town", "place:village", "place:suburb", "place:city", "admin:townland"):
            hubs[(n, c)].append((la * 111.2, ln * 66.4, 5 if k != "admin:townland" else 2.5))
    near: dict[tuple, list[str]] = {}
    memo: dict[tuple, str] = {}
    changed = 0
    for s in sales:
        for st_ in dict.fromkeys([n[1] for n in s.nums]):
            if len(st_) < 7 or st_ in have:
                continue
            for loc in s.locs:
                hub = (loc, s.county)
                if hub not in hubs or len(hubs[hub]) > 3:
                    continue
                if hub not in near:
                    near[hub] = sorted({keys[i] for x, y, rad in hubs[hub] for i in xy.query_ball_point((x, y), rad)
                                        if cty[i] == s.county})
                m = memo.get((hub, st_))
                if m is None:
                    # one or two letters different, same first letter
                    pool = [k for k in near[hub] if k[0] == st_[0] and abs(len(k) - len(st_)) <= 2]
                    m = memo[(hub, st_)] = (difflib.get_close_matches(st_, pool, n=1, cutoff=0.9) or [""])[0]
                if m:
                    s.nums += [(n, m) for n, x in s.nums if x == st_]
                    s.streets.append(m)
                    changed += 1
                    break
    return changed


class Refiner:
    def __init__(self, sales: list[Sale], sources=("planning", "osm")):
        addr = pd.read_parquet(CACHE / "osm_ireland/addresses.parquet")
        plan = pd.read_parquet(CACHE / "planning_points.parquet",
                               columns=["PlanningAuthority", "DevelopmentAddress", "DevelopmentPostcode", "lat", "lng"])
        plan = plan[plan.lat.between(51.3, 55.5) & plan.lng.between(-10.8, -5.9)]
        auth = plan.PlanningAuthority.str.replace(r" (?:City and County|County|City) Council$", "", regex=True)
        plan["county"] = auth.replace(AUTHORITY_COUNTY)
        text = plan.DevelopmentAddress + " " + plan.DevelopmentPostcode.fillna("")
        ecx = text.str.extract(_EC)
        plan["ec"] = (ecx[0].fillna("") + ecx[1].fillna("")).str.upper()

        # Routing-key lookup: which Eircode areas do the nearest known Eircodes belong to?
        k1 = plan.loc[plan.ec != "", ["ec", "lat", "lng"]]
        k2 = addr.loc[addr.eircode_norm.str.len() == 7, ["eircode_norm", "lat", "lng"]].rename(columns={"eircode_norm": "ec"})
        k = pd.concat([k1, k2], ignore_index=True)
        self.rk_arr = k.ec.str[:3].to_numpy()
        self.known_rk = {r for r, n in pd.Series(self.rk_arr).value_counts().items() if n >= 15}
        self.rk_tree = cKDTree(np.c_[k.lat * 111.2, k.lng * 66.4])

        # Named towns/townlands for the second form of corroboration
        pl = pd.read_parquet(CACHE / "osm_ireland/places.parquet")
        pl = pl[pl.name_norm.str.len() >= 4]
        self.places = defaultdict(list)
        for n, kind, la, ln in zip(pl.name_norm, pl.kind, pl.lat, pl.lng):
            radius = {"place:city": 8, "place:town": 5, "admin:townland": 2.5}.get(kind, 3.5)
            self.places[n].append((la, ln, radius))
        # Names of towns/villages/suburbs/townlands: never treat these as an estate or a house name.
        estate_kinds = pl.kind.str.startswith(("landuse:", "building:"))
        self.areas = {squash(n) for n in pl.name_norm[~estate_kinds]}

        # Only index keys some sale asks for, so memory stays small.
        need_num = {n for s in sales for n in s.nums}
        need_street = {x for s in sales for x in s.streets} | {n[1] for s in sales for n in s.nums}
        need_name = {s.name for s in sales if s.name}
        self.by_num, self.by_street, self.by_name = defaultdict(list), defaultdict(list), defaultdict(list)
        self.by_ec = defaultdict(list)
        lat, lng, cty, src = [], [], [], []

        def add(num, words, la, ln, c, source):
            i = len(lat)
            lat.append(la); lng.append(ln); cty.append(c); src.append(source)
            key = ""
            for j, w in enumerate(words[:MAX_WORDS]):
                key += w
                if num:
                    if (num, key) in need_num:
                        self.by_num[(num, key)].append(i)
                    if key in need_street:
                        self.by_street[key].append((i, int(re.match(r"\d+", num).group())))
                elif key in need_name:
                    self.by_name[key].append(i)

        if "planning" in sources:
            for a, la, ln, c, e in zip(plan.DevelopmentAddress, plan.lat, plan.lng, plan.county, plan.ec):
                num, words = split_ref(a)
                if e:
                    self.by_ec[e].append(len(lat))
                add(num, words, la, ln, c, "planning")
        if "osm" in sources:
            a = addr[(addr.house_num_norm.str.match(r"^\d+[A-Z]?$")) & (addr.street_norm != "")]
            for n, st, sub, la, ln, c in zip(a.house_num_norm, a.street_norm, a.suburb_norm, a.lat, a.lng, a.county):
                add(n, st.split(), la, ln, c, "osm")
            st = pd.read_parquet(CACHE / "osm_ireland/streets.parquet", columns=["street_norm", "lat", "lng", "county"])
            es = pl.loc[estate_kinds & (pl.county != ""), ["street_norm", "lat", "lng", "county"]]
            for x in (st, es):
                for w, la, ln, c in x.itertuples(index=False, name=None):
                    if squash(w) in need_street:
                        self.by_street[squash(w)].append((len(lat), 10**6))
                        lat.append(la); lng.append(ln); cty.append(c); src.append("street")
        self.lat, self.lng, self.cty, self.src = np.array(lat), np.array(lng), np.array(cty), np.array(src)

    def corroborated(self, s: Sale, ids: np.ndarray) -> np.ndarray:
        """Keep candidates whose surroundings agree with the sale's Eircode area or named town."""
        if s.rk in self.known_rk:
            _, nn = self.rk_tree.query(np.c_[self.lat[ids] * 111.2, self.lng[ids] * 66.4], k=6)
            ok = (self.rk_arr[nn] == s.rk).any(axis=1)
            if s.ec or s.county == "Dublin":  # an Eircode is decisive, even across a county line
                return ids[ok]
        ids = ids[self.cty[ids] == s.county]
        if not len(ids):
            return ids
        ok = np.zeros(len(ids), bool)
        for loc in s.locs:
            for la, ln, radius in self.places.get(loc, ()):
                ok |= km(self.lat[ids], self.lng[ids], la, ln) <= radius
        return ids[ok]

    def one_place(self, ids: np.ndarray, spread_km: float):
        """Median point if all candidates sit together, else None."""
        if not len(ids):
            return None
        la, ln = np.median(self.lat[ids]), np.median(self.lng[ids])
        return (la, ln) if km(self.lat[ids], self.lng[ids], la, ln).max() <= spread_km else None

    def house(self, s: Sale, skip_ec: bool = False):
        own = set(self.by_ec.get(s.ec, ())) if skip_ec else set()  # testing: hide the sale's own record
        if s.ec and s.ec in self.by_ec and not skip_ec:
            p = self.one_place(np.array(self.by_ec[s.ec]), 0.3)
            if p:
                return *p, "planning_eircode", s.ec
        for key in s.nums:
            ids = self.by_num.get(key)
            if not ids:
                continue
            ids = [i for i in ids if i not in own] if own else ids
            if not ids:
                continue
            ids = self.corroborated(s, np.array(ids))
            p = self.one_place(ids, 0.25)
            if p:
                osm = ids[self.src[ids] == "osm"]
                if len(osm):
                    return *(self.one_place(osm, 0.25) or p), "osm_address_v2", " ".join(key)
                return *p, "planning_address", " ".join(key)
        # Named house. A townland or multi-property name spreads out and is rejected.
        if s.name and not s.nums and len(s.name) >= 6 and s.name not in self.areas:
            ids = [i for i in self.by_name.get(s.name, ()) if i not in own]
            if ids:
                p = self.one_place(self.corroborated(s, np.array(ids)), 0.15)
                if p:
                    return *p, "planning_housename", s.name
        return None

    def estate(self, s: Sale):
        """Nearest numbered house on the same street, or the middle of the estate."""
        keys = [(st, int(re.match(r"\d+", n).group())) for n, st in s.nums] + [(st, None) for st in s.streets]
        for st, num in keys:
            hits = self.by_street.get(st) if st not in self.areas or num is not None else None
            if not hits:
                continue
            nums = dict(hits)
            ids = self.corroborated(s, np.array(list(nums)))
            p = self.one_place(ids, 0.8)
            if not p:
                continue
            if num is not None:
                near = min(ids, key=lambda i: abs(nums[i] - num))
                if abs(nums[near] - num) <= 6:
                    return self.lat[near], self.lng[near], "neighbour_v2", f"~{nums[near]} {st}"
            if st not in self.areas:
                return *p, "estate_v2", st
        return None


def load_sales(d: pd.DataFrame):
    """Unique (address, county, eircode) -> Sale, filling Eircodes from later sales of the same address."""
    ec = d.Eircode.map(normalize_eircode)
    key = d.Address.fillna("").map(normalize_street).map(lambda a: _COUNTY.sub("", a).strip()) + "|" + d.County
    known = pd.DataFrame({"k": key[ec != ""], "ec": ec[ec != ""]}).drop_duplicates().groupby("k").ec.agg(["first", "size"])
    known = known.loc[known["size"] == 1, "first"]
    ec = ec.where(ec != "", key.map(known).fillna(""))
    u = pd.DataFrame({"Address": d.Address.fillna(""), "County": d.County, "ec": ec, "k": key})
    ecaf = pd.read_parquet(CACHE / "ecaf_ppr.parquet", columns=[
        "eircode_norm", "house_num_norm", "street_norm", "group_norm", "loc1_norm", "loc2_norm", "loc3_norm"])
    ecaf = ecaf[ecaf.eircode_norm.isin(set(ec))]
    emap = {r[0]: r[1:] for r in ecaf.itertuples(index=False, name=None)}
    return u, emap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true", help="Test planning-only matching on homes with a known OSM point")
    args = ap.parse_args()
    d = pd.read_parquet(SRC)
    u, emap = load_sales(d)
    d["geo_level"] = d.geo_precision.map(LEVEL)

    if args.validate:
        t = d.geo_precision.isin(["rooftop_address", "rooftop_eircode"])
        uu = u[t].assign(lat=d.lat, lng=d.lng).drop_duplicates(["Address", "County"]).sample(60000, random_state=0)
        sales = [Sale(a, c, e, emap.get(e)) for a, c, e in zip(uu.Address, uu.County, uu.ec)]
        r = Refiner(sales, sources=("planning",))
        for fn in ("house", "estate"):
            rows = [(i, *x) for i, s in enumerate(sales) if (x := getattr(r, fn)(s))]
            v = pd.DataFrame(rows, columns=["i", "lat", "lng", "how", "label"])
            ref = uu.iloc[v.i]
            v["m"] = km(v.lat, v.lng, ref.lat.to_numpy(), ref.lng.to_numpy()) * 1000
            v["a"], v["c"] = ref.Address.to_numpy(), ref.County.to_numpy()
            g = v.groupby("how").m
            print(pd.DataFrame({"n": g.size(), "median_m": g.median(), "<50m": g.apply(lambda x: (x < 50).mean()),
                                "<100m": g.apply(lambda x: (x < 100).mean()), "<250m": g.apply(lambda x: (x < 250).mean()),
                                ">1km": g.apply(lambda x: (x > 1000).mean())}).round(3).to_string())
            print(v[v.m > 1000].head(12)[["how", "label", "m", "a", "c"]].to_string())
        # Second test, on sales the first pass could NOT place: hide the Eircode match, compare with it.
        uu = u[(d.geo_level != "house")].drop_duplicates(["Address", "County", "ec"])
        uu = uu[uu.ec != ""]
        old = d.loc[uu.index, ["lat", "lng"]].to_numpy()
        lvl = d.loc[uu.index, "geo_level"].to_numpy()
        sales = [Sale(a, c, e, emap.get(e)) for a, c, e in zip(uu.Address, uu.County, uu.ec)]
        respell(sales)
        r = Refiner(sales)
        rows = []
        base = []
        for s, (la, ln), lv in zip(sales, old, lvl):
            t = r.one_place(np.array(r.by_ec[s.ec]), 0.3) if s.ec in r.by_ec else None
            if t and la == la:
                base.append((lv, float(km(la, ln, t[0], t[1])) * 1000))
            if t and (x := r.house(s, skip_ec=True)) and lv in ("street", "estate", "neighbour") and (
                    x[2] == "planning_housename" or km(x[0], x[1], la, ln) > 1.0):
                continue
            if s.ec in r.by_ec and (t := r.one_place(np.array(r.by_ec[s.ec]), 0.3)) and (x := r.house(s, skip_ec=True)):
                rows.append((x[2], s.county == "Dublin", float(km(t[0], t[1], x[0], x[1])) * 1000))
        b = pd.DataFrame(base, columns=["pass1_level", "m"]).groupby("pass1_level").m
        print("\nHow far off the pass 1 points are, by level:")
        print(pd.DataFrame({"n": b.size(), "median_m": b.median(), "p90_m": b.quantile(0.9)}).round(0).to_string())
        v = pd.DataFrame(rows, columns=["how", "dublin", "m"])
        g = v.groupby(["how", "dublin"]).m
        print("\nSales pass 1 could not place, checked against their Eircode's own point:")
        print(pd.DataFrame({"n": g.size(), "median_m": g.median(), "<50m": g.apply(lambda x: (x < 50).mean()),
                            "<100m": g.apply(lambda x: (x < 100).mean()), "<250m": g.apply(lambda x: (x < 250).mean()),
                            ">1km": g.apply(lambda x: (x > 1000).mean())}).round(3).to_string())
        return

    todo = d.geo_level != "house"
    uu = u[todo].drop_duplicates(["Address", "County", "ec"])
    sales = [Sale(a, c, e, emap.get(e)) for a, c, e in zip(uu.Address, uu.County, uu.ec)]
    print(f"Respelled {respell(sales):,} of {len(sales):,} addresses")
    r = Refiner(sales)
    res = {}
    weak = set(zip(*[u.loc[d.geo_level.isin(["townland", "town", "none"]), c] for c in ("Address", "County", "ec")]))
    old = d.loc[uu.index, ["lat", "lng"]].to_numpy()
    for key, s, (la, ln) in zip(zip(uu.Address, uu.County, uu.ec), sales, old):
        x = r.house(s)
        if x and key not in weak:
            # already on a street: ignore name-only matches, and anything that contradicts that street
            if x[2] == "planning_housename" or (x[2] != "planning_eircode" and km(x[0], x[1], la, ln) > 1.0):
                x = None
        if not x and key in weak:
            x = r.estate(s)
        if x:
            res[key] = x
    keys = list(zip(u.Address, u.County, u.ec))
    hit = [res.get(k) if t else None for k, t in zip(keys, todo)]
    mask = np.array([h is not None for h in hit])
    new = pd.DataFrame([h for h in hit if h], columns=["lat", "lng", "geo_precision", "matched_label"], index=d.index[mask])
    d["geo_precision_v1"] = d.geo_precision
    # Street-level records only take house results; weaker ones take any improvement.
    for c in new:
        d.loc[mask, c] = new[c]
    d.loc[mask, "geo_source"] = "refine_v2"
    d["geo_level"] = d.geo_precision.map(LEVEL)

    # Same address sold more than once: share the house point.
    good = d.geo_level.eq("house")
    pt = pd.DataFrame({"k": u.k[good], "lat": d.lat[good], "lng": d.lng[good]}).groupby("k")[["lat", "lng"]].agg(["median", "min", "max"])
    tight = ((pt["lat"]["max"] - pt["lat"]["min"]) < 0.002) & ((pt["lng"]["max"] - pt["lng"]["min"]) < 0.003)
    pt = pt[tight]
    sib = ~good & u.k.isin(pt.index)
    d.loc[sib, "lat"] = u.k[sib].map(pt["lat"]["median"])
    d.loc[sib, "lng"] = u.k[sib].map(pt["lng"]["median"])
    d.loc[sib, "geo_precision"], d.loc[sib, "geo_source"] = "same_address", "refine_v2"
    d["geo_level"] = d.geo_precision.map(LEVEL)
    d.to_parquet(OUT, index=False)

    before = d.geo_precision_v1.map(LEVEL)
    order = ["house", "neighbour", "street", "estate", "townland", "town", "none"]
    print(pd.DataFrame({"before": before.value_counts(), "after": d.geo_level.value_counts()}).reindex(order)
          .assign(before_pct=lambda x: x.before / len(d) * 100, after_pct=lambda x: x.after / len(d) * 100).round(1).to_string())
    print(d.geo_precision[d.geo_source == "refine_v2"].value_counts().to_string())
    print(pd.crosstab(before, d.geo_level).to_string())


if __name__ == "__main__":
    main()
