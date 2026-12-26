"""New estates around Dublin: spots where hundreds of new homes sold and next to nothing sold before.

Uses only homes placed on their street, estate or door. A spot also needs some homes pinned by house number,
so one badly matched street name can't invent an estate. "Before" can only mean since 2010, when the register starts.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from geo.normalize import normalize_street
from viz.style import ROOT

R = 0.45                                   # km around the middle of the estate
CITY = (53.3478, -6.2597); REACH = 48      # km
SKIP = re.compile(r"\d|^(?:DUBLIN|COUNTY|MEATH|KILDARE|WICKLOW|LOUTH|CO)\b|^(?:BLOCK|APARTMENT|APT|THE)\b|"
                  r"\b(?:ROAD|STREET|AVENUE|DRIVE|CRESCENT|LANE|WAY|CLOSE|LAWN|WALK|GREEN|SQUARE|RISE|COURT|PLACE|TERRACE|GARDENS|ROW|HOUSE)$")


def find(h: pd.DataFrame, limit=16):
    """h: one row per home (first sale) with lat, lng, geo_level, is_new, year, Address, County, h."""
    xy = lambda la, ln: np.c_[np.asarray(la) * 111.2, np.asarray(ln) * 66.4]
    g = h[h.geo_level.isin(["house", "neighbour", "street", "estate"])]
    g = g[np.hypot((g.lat - CITY[0]) * 111.2, (g.lng - CITY[1]) * 66.4) < REACH].reset_index(drop=True)
    P = xy(g.lat, g.lng); tree = cKDTree(P); new = g.is_new.to_numpy(); yr = g.year.to_numpy(); pinned = g.geo_level.isin(["house", "neighbour"]).to_numpy()
    towns = pd.read_parquet(ROOT / "geo_cache/osm_ireland/places.parquet")
    towns = set(towns.name_norm[towns.kind.isin(["place:town", "place:village", "place:suburb", "place:city"])])
    n = g[new]; cells = pd.DataFrame({"a": (n.lat * 111.2 / .3).round(), "b": (n.lng * 66.4 / .3).round(), "lat": n.lat, "lng": n.lng}).groupby(["a", "b"])
    c = cells[["lat", "lng"]].median()[cells.size() >= 40]
    cand = []
    for q in xy(c.lat, c.lng):
        for _ in range(4):
            i = np.array(tree.query_ball_point(q, R)); q = P[i[new[i]]].mean(axis=0)
        i = np.array(tree.query_ball_point(q, R)); j = i[new[i]]
        start = int(np.quantile(yr[j], .03)); before = int((yr[i] < start).sum())
        if len(j) >= 150 and start >= 2013 and before <= .03 * len(i) and len(j) >= .85 * len(i) and pinned[j].mean() >= .15:
            cand.append((len(j), start, before, q, i, j))
    out = []
    for m, start, before, q, i, j in sorted(cand, key=lambda x: -x[0]):
        if any(np.hypot(*(q - o["q"])) < 1.3 for o in out):
            continue
        parts = Counter(); wh = Counter()
        for a, co in zip(g.Address.iloc[j], g.County.iloc[j]):
            for s in {normalize_street(re.sub(r"^\W*(?:NO\.?|APT\.?|APARTMENT)?\s*\d+\w?\s+", "", x.strip().upper())) for x in a.split(",")}:
                if s == "DUBLIN": continue
                if s in towns: wh[s] += 1
                elif s and s != co.upper() and not SKIP.search(s): parts[s] += 1
        span = P[j]; d = np.abs(span - q); w = np.quantile(d, .97, axis=0) + .12
        la, ln = q[0] / 111.2, q[1] / 66.4
        nice = lambda s: re.sub(r"^Saint ", "St ", s.title())
        big = [nice(s) for s, v in parts.most_common(4) if v >= max(12, .04 * m)]
        town = nice(wh.most_common(1)[0][0]) if wh and wh.most_common(1)[0][1] >= .2 * m else ""
        lead = big[0] if big and (parts.most_common(1)[0][1] >= .3 * m or not town) else town      # one estate dominates, or it's an area
        out.append(dict(q=q, n=lead, w=town if town != lead else "", e=[s for s in big if s != lead][:3], c=g.County.iloc[j].mode()[0], k=int(m), y=start, b=before,
                        la=round(la, 5), ln=round(ln, 5), box=[round(float(v), 5) for v in (ln - w[1] / 66.4, la - w[0] / 111.2, ln + w[1] / 66.4, la + w[0] / 111.2)],
                        by=[int((yr[j] <= t).sum()) for t in range(2010, 2026)], top=(parts.most_common(4), wh.most_common(3)), pin=round(float(pinned[j].mean()), 2), all=len(i)))
        if len(out) == limit: break
    return out


if __name__ == "__main__":
    from geo.properties import load
    d = load(); d = d[d.lat.notna()].sort_values("date_of_sale")
    d["is_new"] = d["Description of Property"].fillna("").str.contains("^New|Nua", regex=True)
    for e in find(d.drop_duplicates("pid"), 40):
        print(e["k"], e["y"], "before", e["b"], "all", e["all"], "pinned", e["pin"], e["la"], e["ln"], e["n"], "|", e["w"], e["e"], e["top"], e["by"])
