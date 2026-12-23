"""Turn 2024-25 Dublin sales into a terrain where height is the typical price. Writes grids for Blender."""

import json
import sys

import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.ops import unary_union

from geo.properties import load
from viz.style import PAPER, RELIEF, ramp, rgb

X0, X1, Y0, Y1, PX = 700_000, 731_500, 720_500, 750_500, 40
FLOOR = 250_000


def main(out):
    d = load()
    d = d[(d.year >= 2024) & (d["Not Full Market Price"] == "No") & d.paid.between(100_000, 4e6) & ~d.is_multi
          & d.geo_level.isin(["house", "neighbour", "street", "estate"])]
    to = Transformer.from_crs(4326, 2157, always_xy=True)
    x, y = to.transform(d.lng.to_numpy(), d.lat.to_numpy())
    W, H = int((X1 - X0) / PX), int((Y1 - Y0) / PX)
    c, r = ((x - X0) / PX).astype(int), ((Y1 - y) / PX).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    cnt, tot = np.zeros((H, W)), np.zeros((H, W))
    np.add.at(cnt, (r[ok], c[ok]), 1); np.add.at(tot, (r[ok], c[ok]), np.log(d.paid.to_numpy()[ok]))
    # From wide to narrow: each finer scale only counts as much as it has sales (25 sales = half weight),
    # so a couple of mansions can't build a mountain on their own.
    lp = None
    for s_m in (1800, 900, 500, 300):
        s = s_m / PX
        n = gaussian_filter(cnt, s) * 2 * np.pi * s * s
        t = gaussian_filter(tot, s) * 2 * np.pi * s * s
        lp = t / np.maximum(n, 1e-6) if lp is None else (t + 25 * lp) / (n + 25)
    price = np.exp(lp)
    near = gaussian_filter(cnt, 330 / PX) * 2 * np.pi * (330 / PX) ** 2  # roughly: sales within a 5 minute walk
    cover = np.clip((near - 4) / 11, 0, 1); cover = cover * cover * (3 - 2 * cover)

    g = json.loads((RELIEF / "data/raw/counties/ireland.geojson").read_text())
    polys = [shapely.transform(shapely.geometry.shape(f["geometry"]), to.transform, interleaved=False).buffer(0) for f in g["features"]]
    dub = json.loads((RELIEF / "data/boundary/county_dublin_itm.geojson").read_text())
    polys += [shapely.geometry.shape(f["geometry"]).buffer(0) for f in dub.get("features", [{"geometry": dub.get("geometry", dub)}])]
    land_g = unary_union(polys)
    land = rasterize([(land_g, 1)], (H, W), transform=from_origin(X0, Y1, PX, PX)).astype(bool)
    edge = distance_transform_edt(land) * PX
    shore = np.clip(edge / 750, 0, 1); shore = np.sin(shore * np.pi / 2)
    h = np.maximum(price - FLOOR, 0) * cover * (0.12 + 0.88 * shore) * land
    h = gaussian_filter(h, 2.2) * land
    col = ramp(np.maximum(price, FLOOR)); base = rgb("#F1F1EC")
    a = np.clip(cover * 1.5, 0, 1)[..., None]
    alb = base * (1 - a) + col * a
    # A thin contour every EUR 100k makes it read as a real map.
    lev = (FLOOR + h) / 50_000; gy, gx = np.gradient(lev)
    line = np.clip(1.1 - np.abs(lev - np.round(lev)) / (np.hypot(gx, gy) + 1e-6), 0, 1) * (h > 60_000)
    alb = alb * (1 - 0.30 * line[..., None])
    np.save(f"{out}/h.npy", h.astype("f4")); np.save(f"{out}/land.npy", land); np.save(f"{out}/alb.npy", alb.astype("f4"))

    pk = {}
    for name, lat, lng in [("Dalkey", 53.2765, -6.103), ("Howth", 53.378, -6.066), ("Malahide", 53.4475, -6.150), ("Clontarf", 53.364, -6.200),
                           ("Ballsbridge", 53.327, -6.228), ("Ranelagh", 53.321, -6.258), ("Blackrock", 53.300, -6.180), ("Foxrock", 53.267, -6.175),
                           ("Castleknock", 53.373, -6.365), ("Finglas", 53.391, -6.300), ("Tallaght", 53.287, -6.365), ("Swords", 53.459, -6.220),
                           ("Clondalkin", 53.322, -6.395), ("City centre", 53.3495, -6.260), ("Rathgar", 53.311, -6.275), ("Dún Laoghaire", 53.291, -6.135)]:
        px, py = to.transform(lng, lat); cc, rr = int((px - X0) / PX), int((Y1 - py) / PX); k = int(900 / PX)
        r0, c0 = max(rr - k, 0), max(cc - k, 0); win = h[r0:rr + k, c0:cc + k]
        i, j = np.unravel_index(win.argmax(), win.shape) if win.max() > 300_000 else (rr - r0, cc - c0)
        q = np.hypot(x - px, y - py) < 1000
        pk[name] = dict(col=int(c0 + j), row=int(r0 + i), h=float(h[r0 + i, c0 + j]), median=float(d.paid[q].median()), n=int(q.sum()))
    json.dump(dict(W=W, H=H, px=PX, n=int(ok.sum()), places=pk), open(f"{out}/meta.json", "w"))
    for k, v in pk.items():
        print(f"{k:14} median €{v['median']:>10,.0f}  n={v['n']:4}  summit €{v['h'] + FLOOR:,.0f}")
    print("sales", ok.sum(), "max", h.max() + FLOOR)


if __name__ == "__main__":
    main(sys.argv[1])
