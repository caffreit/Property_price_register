"""The cream and mustard look (from Ivan's personal site) plus helpers shared by the later posters."""
import json

import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin

from geo.properties import load
from viz.style import RELIEF, ROOT, font, rgb

Image.MAX_IMAGE_PIXELS = None
PAPER, INK, MUTED, RULE, YELLOW = "#FAF7F1", "#1C1B18", "#625E55", "#CFC8BA", "#E2B32C"
OUT = ROOT / "plots/posters"
TO_ITM = Transformer.from_crs(4326, 2157, always_xy=True)
# Ireland on a 4:5 page: metres of the top-left corner, and page width in metres
LEFT, TOP, SPAN = 594_000 - 462 * 655, 740_000 + 462 * 672, 462 * 1080


def sales(since=2010):
    """Full-price sales of single homes, with ITM x/y. Town-level sales are spread over known homes within 2.5 km."""
    d = load()
    d = d[(d["Not Full Market Price"] == "No") & ~d.is_multi & d.paid.between(20_000, 2e7) & (d.year >= since)]
    placed = d[d.lat.notna()].copy()
    placed["x"], placed["y"] = TO_ITM.transform(placed.lng.to_numpy(), placed.lat.to_numpy())
    from scipy.spatial import cKDTree
    good = placed.geo_level.isin(["house", "neighbour", "street", "estate"]).to_numpy(); town = (placed.geo_level == "town").to_numpy()
    xy = placed[["x", "y"]].to_numpy(); rng = np.random.default_rng(1); g = np.flatnonzero(good); tree = cKDTree(xy[g])
    pts, inv = np.unique(xy[town], axis=0, return_inverse=True); new = xy[town].copy()
    for i, hits in enumerate(tree.query_ball_point(pts, 2500)):
        if hits:
            m = inv.ravel() == i; new[m] = xy[g[rng.choice(hits, m.sum())]]
    xy[town] = new; placed["x"], placed["y"] = xy.T
    return placed, len(d)


def geoms(path):
    return [shapely.make_valid(shapely.transform(shapely.geometry.shape(f["geometry"]), TO_ITM.transform, interleaved=False))
            for f in json.loads((RELIEF / path).read_text())["features"]]


def ireland(W, H):
    """Relief lightness, Republic mask and whole-island mask, each W x H."""
    km = SPAN / W; im = Image.open(RELIEF / "renders/ireland_frost_A2.png").convert("L")
    ph = 560_000 / im.height; bl, bt = 594_000 - im.width * ph / 2, 1_020_000
    box = [(LEFT - bl) / ph, (bt - TOP) / ph, (LEFT + SPAN - bl) / ph, (bt - TOP + H * km) / ph]
    light = np.asarray(im.transform((W, H), Image.Transform.EXTENT, box, Image.Resampling.BICUBIC)).astype("f4") / 255
    def mask(p):
        b = rasterize([(g, 1) for g in geoms(p)], (H * 2, W * 2), transform=from_origin(LEFT, TOP, km / 2, km / 2), dtype="uint8")
        return b.reshape(H, 2, W, 2).mean((1, 3), dtype="f4")
    return light, mask("data/raw/counties/tailte.geojson"), mask("data/raw/counties/ireland.geojson")


def writer(d, k=1.0):
    def T(x, y, s, size, wt=400, disp=False, fill=INK, an="la", **kw):
        d.text((x * k, y * k), s, font=font(round(size * k), wt, disp), fill=fill, anchor=an, **kw)
    return T


def save(im, name, share=(1440, 1800)):
    im.save(OUT / f"{name}.png", dpi=(300, 300)); im.resize(share, Image.Resampling.LANCZOS).save(OUT / f"{name}_share.jpg", quality=92); print("saved", name)
