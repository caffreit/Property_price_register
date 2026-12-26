"""Build the data behind plots/budget_map/index.html.

One dot = one home. A home sold three times is one dot whose three sales are in its history.
Homes that share a map point (a street's midpoint, an apartment block) are fanned out around it.
"""
import base64
import gzip
import json
import re
import shutil

import numpy as np
import pandas as pd

from geo.properties import load
from viz.estates import find
from viz.style import ROOT

OUT = ROOT / "plots/budget_map/data"
LEVELS = ["house", "neighbour", "street", "estate", "townland", "town"]
CHUNK = 3000
STREETY = re.compile(r"\b(?:ESTATE|TERRACE|ROAD|STREET|COURT|CLOSE|DRIVE|GROVE|AVENUE|CRESCENT|APARTMENTS|GARDENS|LAWNS?|DOWNS|MANOR|HEIGHTS)$")
CX, CY = 0.4778, 0.3240  # fixed Web Mercator origin (0..1) near the middle of Ireland
UNIT = 1e-9


def merc(lat, lng):
    return (lng + 180) / 360, (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2


def fan_out(h):
    """Give homes on the same point their own spot. Rough locations scatter over the area they could be in."""
    g = h.groupby([h.lat.round(5), h.lng.round(5)])
    i, n = g.cumcount().to_numpy(), g.pid.transform("size").to_numpy()
    lev = h.lev.to_numpy(); rng = np.random.default_rng(7)
    ang = i * 2.399963; dist = np.where(lev <= 1, 4.0, 8.0) * np.sqrt(i)
    rough = lev >= 4
    R = np.minimum(np.where(lev == 4, 500, 1300), 28 * np.sqrt(n))
    ang = np.where(rough, rng.random(len(h)) * 2 * np.pi, ang); dist = np.where(rough, R * np.sqrt(rng.random(len(h))), dist)
    lat = h.lat + dist * np.sin(ang) / 111_200
    return lat, h.lng + dist * np.cos(ang) / (111_320 * np.cos(np.radians(h.lat)))


def pack(name, *arrays):
    raw = b"".join(a.tobytes() for a in arrays)
    b = base64.b64encode(gzip.compress(raw, 6)).decode()
    (OUT / f"{name}.js").write_text(f'window.__cloud("{b}");')
    return len(b)


def places(s, counties):
    pl = pd.read_parquet(ROOT / "geo_cache/osm_ireland/places.parquet")
    rad = {"place:city": 5, "place:town": 3, "place:suburb": 1.3, "place:village": 2, "place:neighbourhood": 0.9}
    pl = pl[pl.kind.isin(rad)]; pl["r"] = pl.kind.map(rad)
    pl = pl.sort_values("r", ascending=False).drop_duplicates(["name_norm", "county"])
    good = s[s.lev <= 4]
    x, y = good.lng.to_numpy() * 66.4, good.lat.to_numpy() * 111.2
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[x, y]); paid, yr = good.paid.to_numpy(), good.year.to_numpy(); new = good.is_new.to_numpy()
    rows = []
    for nm, la, ln, c, r in zip(pl.name_norm, pl.lat, pl.lng, pl.county, pl.r):
        i = np.array(tree.query_ball_point((ln * 66.4, la * 111.2), r), int)
        if not len(i): continue
        now = i[yr[i] >= 2024]
        if len(now) < 40 or STREETY.search(nm): continue
        med = [round(float(np.median(paid[i[yr[i] == q]])) / 1000) if (yr[i] == q).sum() >= 12 else None for q in range(2010, 2026)]
        old = i[(yr[i] >= 2014) & (yr[i] <= 2015)]
        rows.append(dict(n=nm.title().replace(" And ", " and ").replace(" Of ", " of "), c=c, la=round(la, 4), ln=round(ln, 4), r=r, m=round(float(np.median(paid[now])) / 1000),
                         k=len(now), y=med, g=round(float(np.median(paid[now]) / np.median(paid[old])), 2) if len(old) >= 40 else None,
                         nw=round(float(new[now].mean()), 2), q=float(np.log(np.percentile(paid[now], 75) / np.percentile(paid[now], 25)))))
    V = np.array([[np.log(p["m"]) * 15, (p["g"] or 1.9) * 1.6, p["q"] * 1.5, p["nw"] * 1.0] for p in rows]); XY = np.array([[p["ln"] * 66.4, p["la"] * 111.2] for p in rows])
    for a, p in enumerate(rows):
        d = np.linalg.norm(V - V[a], axis=1); d[np.linalg.norm(XY - XY[a], axis=1) < 25] = 99
        tw = []
        for b in np.argsort(d):
            if d[b] < 99 and all(np.linalg.norm(XY[b] - XY[t]) > 12 for t in tw): tw.append(int(b))
            if len(tw) == 4: break
        p["t"] = tw; del p["q"]
    return rows


def main():
    d = load()
    d = d[d.lat.notna()].copy()
    d["lev"] = d.geo_level.map({n: i for i, n in enumerate(LEVELS)}).astype(int)
    d["is_new"] = d["Description of Property"].fillna("").str.contains("^New|Nua", regex=True)
    d["fmp"] = (d["Not Full Market Price"] == "No") & ~d.is_multi & d.paid.between(15_000, 6e7)
    counties = sorted(d.County.unique())
    d = d.sort_values(["pid", "date_of_sale"])
    best = d.sort_values("lev", kind="stable").drop_duplicates("pid")[["pid", "lat", "lng", "lev", "County"]]
    best = best[best.pid.isin(d.pid[d.fmp])]                       # homes with at least one ordinary sale
    best["lat"], best["lng"] = fan_out(best.sort_values("pid"))
    # neighbours sit next to each other in the files, so a click loads one small chunk
    best["o"] = (best.lat / 0.05).astype(int) * 10_000 + ((best.lng + 11) / 0.08).astype(int)
    best = best.sort_values(["o", "lat"]).reset_index(drop=True); best["h"] = best.index
    d = d.merge(best[["pid", "h"]], on="pid").sort_values(["h", "date_of_sale"])
    s = d[d.fmp]
    shutil.rmtree(OUT, ignore_errors=True); (OUT / "h").mkdir(parents=True)
    mx, my = merc(best.lat.to_numpy(), best.lng.to_numpy())
    cnt = s.groupby("h").size().reindex(best.h).to_numpy()
    raw = d.drop_duplicates("h")                                   # first sale of each home; fan-out never decides what an estate is
    born = raw.set_index("h").is_new.reindex(best.h).to_numpy(bool)
    month = ((s.year - 2010) * 12 + s.month - 1).to_numpy()
    size = pack("cloud", ((mx - CX) / UNIT).round().astype("<i4"), ((my - CY) / UNIT).round().astype("<i4"),
                np.minimum(s.paid.to_numpy() / 1000, 65535).round().astype("<u2"), month.astype("u1"),
                (best.lev.to_numpy() + 8 * born).astype("u1"), np.minimum(cnt, 255).astype("u1"), best.County.map(counties.index).to_numpy().astype("u1"))
    tot = 0
    addr = d.sort_values("date_of_sale").drop_duplicates("h", keep="last").set_index("h").Address.to_dict()
    ecs = d[d.ec_final != ""].drop_duplicates("h").set_index("h").ec_final.to_dict()
    cur, buf = 0, {}
    def flush():
        nonlocal tot
        t = json.dumps(buf, separators=(",", ":"), ensure_ascii=False); tot += len(t)
        (OUT / f"h/{cur}.js").write_text(f"window.__homes({cur},{t});")
    for h, dt, pr, pa, f, nw in zip(d.h, d.date_of_sale.dt.strftime("%Y%m%d").astype(int), d.Price.round().astype(int), d.paid.round().astype(int), d.fmp, d.is_new):
        if h // CHUNK != cur:
            flush(); cur, buf = h // CHUNK, {}
        if h not in buf: buf[h] = [addr[h], ecs.get(h, ""), []]
        buf[h][2].append([dt, pa, int(f) | int(nw) << 1 | int(pa != pr) << 2])
    flush()
    P = places(s, counties)
    E = [{k: e[k] for k in ("n", "w", "e", "c", "k", "y", "b", "la", "ln", "box", "by")} for e in find(raw)]
    nat = s.groupby("year").paid.median().div(1000).round().astype(int).tolist()
    meta = dict(H=len(best), S=len(s), cx=CX, cy=CY, unit=UNIT, chunk=CHUNK, counties=counties, nat=nat, places=P, estates=E, last=int(month.max()),
                bounds={c: [round(float(v), 3) for v in (g.lng.quantile(.01), g.lat.quantile(.01), g.lng.quantile(.99), g.lat.quantile(.99))] for c, g in best.groupby("County")})
    (OUT / "meta.js").write_text("window.META=" + json.dumps(meta, separators=(",", ":"), ensure_ascii=False) + ";")
    print(f"{len(best):,} homes, {len(s):,} ordinary sales; cloud {size/1e6:.1f} MB; {cur+1} address files {tot/1e6:.0f} MB; {len(P)} places, {len(E)} new estates")
    print("sold more than once:", int((cnt > 1).sum()), "| levels", np.bincount(best.lev).tolist())
    for n in ("Dalkey", "Ranelagh", "Letterkenny", "Athlone"):
        p = next(q for q in P if q["n"] == n); print(n, p["m"], p["g"], "->", [P[t]["n"] for t in p["t"]])


if __name__ == "__main__":
    main()
