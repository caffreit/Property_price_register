"""The Tide: where half or more of the homes sold cost no more than BUDGET, month by month, as an MP4.

python -m viz.tide [--budget 300000] [--preview out.png]
"""
import argparse
import json
import subprocess

import numpy as np
import shapely
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

from geo.properties import load
from viz.style import RELIEF, ROOT, font, rgb

# Colours from caffreit/personal-site
PAPER, INK, MUTED, YELLOW = "#FAF7F1", "#1C1B18", "#625E55", "#F4CA16"

Image.MAX_IMAGE_PIXELS = None
W, H, FPS, PER_MONTH = 1080, 1350, 30, 3
KM = 0.462  # km per pixel
LEFT, TOP = 594_000 - 1000 * KM * 655, 740_000 + 1000 * KM * 672  # ITM of the frame's top-left corner
CELL = 2000
T0, T1 = 2010.5, 2025.91


def fields(budget):
    d = load()
    d = d[(d["Not Full Market Price"] == "No") & d.lat.notna() & d.paid.between(20_000, 1e7) & ~d.is_multi]
    x, y = Transformer.from_crs(4326, 2157, always_xy=True).transform(d.lng.to_numpy(), d.lat.to_numpy())
    nx, ny = int(W * KM * 1000 / CELL) + 1, int(H * KM * 1000 / CELL) + 1
    c, r = ((x - LEFT) / CELL).astype(int), ((TOP - y) / CELL).astype(int)
    m = ((d.year - 2010) * 12 + d.month - 1).to_numpy(); M = m.max() + 1
    lit = (d.paid <= budget).to_numpy()
    n, k = np.zeros((M, ny, nx), "f4"), np.zeros((M, ny, nx), "f4")
    np.add.at(n, (m, r, c), 1); np.add.at(k, (m, r, c), lit)
    ns, ks = [gaussian_filter(a, (5, 0, 0), mode="constant") for a in (n, k)]  # about a year of sales around each moment
    out, share = [], []
    for i in range(M):
        f = None
        for km in (22, 10, 5):  # wide to narrow; a finer view counts only as far as it has sales
            s = km * 1000 / CELL; a = 2 * np.pi * s * s * 12
            nn, kk = gaussian_filter(ns[i], s) * a, gaussian_filter(ks[i], s) * a
            f = kk / np.maximum(nn, 1e-6) if f is None else (kk + 25 * f) / (nn + 25)
        out.append(f); share.append(ks[i].sum() / ns[i].sum())
    return np.array(out), np.array(share), len(d)


def basemap():
    im = Image.open(RELIEF / "renders/ireland_frost_A2.png").convert("RGB")
    ph = 560_000 / im.height; bl, bt = 594_000 - im.width * ph / 2, 740_000 + 280_000
    box = [(LEFT - bl) / ph, (bt - TOP) / ph, (LEFT + W * KM * 1000 - bl) / ph, (bt - TOP + H * KM * 1000) / ph]
    im = im.transform((W * 2, H * 2), Image.Transform.EXTENT, box, Image.Resampling.BILINEAR).resize((W, H), Image.Resampling.LANCZOS)
    a = np.asarray(im).astype("f4") / 255
    light = np.clip(a @ np.array([.213, .715, .072]) * 1.02, 0, 1)
    tr = from_origin(LEFT, TOP, KM * 500, KM * 500)
    to = Transformer.from_crs(4326, 2157, always_xy=True)
    def geoms(p):
        return [shapely.make_valid(shapely.transform(shapely.geometry.shape(f["geometry"]), to.transform, interleaved=False))
                for f in json.loads((RELIEF / p).read_text())["features"]]
    def mask(gs):
        big = rasterize([(g, 1) for g in gs], (H * 2, W * 2), transform=tr).astype("f4")
        return big.reshape(H, 2, W, 2).mean((1, 3))
    return light, mask(geoms("data/raw/counties/tailte.geojson")), mask(geoms("data/raw/counties/ireland.geojson"))


class Painter:
    def __init__(self, budget):
        self.budget = budget
        self.f, self.share, self.n = fields(budget)
        self.light, self.roi, self.all = basemap()
        yy, xx = np.mgrid[0:H, 0:W]
        self.co = np.array([yy * KM * 1000 / CELL - .5, xx * KM * 1000 / CELL - .5])
        sh = np.clip(self.light[..., None] ** 0.9, 0, 1)
        self.land = rgb("#D9D3C6") * (0.40 + 0.66 * sh)
        warm = np.array([.62, .50, .30]) + np.array([.46, .60, .80]) * sh          # shadows turn amber, not olive
        self.sea = np.clip(rgb("#F8D53A") * warm, 0, 1); self.deep = np.clip(rgb(YELLOW) * warm, 0, 1)
        self.ni = rgb("#EDE9E0") * (0.62 + 0.40 * sh)

    def up(self, g):
        return map_coordinates(g, self.co, order=3, mode="nearest")

    def frame(self, t):
        i = np.clip((t - 2010) * 12 - .5, 0, len(self.f) - 1.001); a = int(i); w = i - a
        f = self.up(self.f[a] * (1 - w) + self.f[a + 1] * w); share = self.share[a] * (1 - w) + self.share[a + 1] * w
        gy, gx = np.gradient(f); gm = np.hypot(gx, gy) + 1e-5
        wet = np.clip((f - .5) / gm + .5, 0, 1)[..., None]                       # crisp anti-aliased shoreline
        depth = np.clip((f - .5) / .42, 0, 1)[..., None]
        px = self.land * (1 - wet) + (self.sea * (1 - depth) + self.deep * depth) * wet
        dist = (.5 - f) / gm
        foam = np.exp(-(dist / 1.5) ** 2) * .9 + np.exp(-((dist - 6) / 1.3) ** 2) * .30 * (f < .5)
        px = px * (1 - foam[..., None]) + rgb("#FFFFFF") * foam[..., None]
        out = rgb(PAPER) * (1 - self.all[..., None]) + self.ni * self.all[..., None]
        out = out * (1 - self.roi[..., None]) + px * self.roi[..., None]
        im = Image.fromarray((np.clip(out, 0, 1) * 255).astype("u1")); d = ImageDraw.Draw(im)
        T = lambda x, y, s, size, wt=400, disp=False, fill=INK, an="la": d.text((x, y), s, font=font(size, wt, disp), fill=fill, anchor=an)
        yr = min(2025, int(t))
        T(56, 44, f"What €{self.budget // 1000}k buys", 82, 800, True)
        T(60, 146, "Yellow: where at least half the homes", 30, 450); T(60, 184, f"sold cost €{self.budget:,} or less.", 30, 450)
        d.rounded_rectangle([60, 262, 420, 404], 10, fill=YELLOW); T(240, 333, str(yr), 136, 800, True, an="mm")
        T(60, 422, f"{share * 100:.0f}% of homes", 34, 650); T(60, 464, "in budget", 34, 450)
        self.line(im, t, share)
        T(60, 1290, "Prices as paid, not adjusted for inflation; VAT added to new builds. Northern Ireland has its own register.", 21, fill=MUTED)
        T(60, 1318, f"{self.n:,} sales, Property Price Register; OpenStreetMap; planning register; NBCO. Relief: Copernicus.", 21, fill=MUTED)
        return im

    def line(self, im, t, share):
        """The share in budget so far. Drawn at 4x and shrunk, so the line and its moving label stay smooth."""
        q4, top, x0, x1, y0 = 4, 1100, 60, 1020, 1240
        s = im.crop((0, top, W, top + 180)).resize((W * q4, 180 * q4), Image.Resampling.BICUBIC); d = ImageDraw.Draw(s)
        X = lambda q: (x0 + (q - T0) / (T1 - T0) * (x1 - x0)) * q4; Y = lambda v: (y0 - top - (v - .2) / .7 * 84) * q4
        def T(x, y, txt, size, wt, fill=INK, an="la", **kw):
            d.text((x, y), txt, font=font(size * q4, wt), fill=fill, anchor=an, **kw)
        base = (y0 - top) * q4
        d.line([(x0 * q4, base), (x1 * q4, base)], fill="#CFC8BA", width=2 * q4)
        ts = np.append(np.arange(T0, t, 1 / 48), t); vals = np.interp((ts - 2010) * 12 - .5, np.arange(len(self.share)), self.share)
        pts = [(X(q), Y(v)) for q, v in zip(ts, vals)]
        r = 2.5 * q4                                                             # a dense run of round stamps: no joints, no steps
        xs = np.arange(pts[0][0], pts[-1][0] + 1)
        for px, py in zip(xs, np.interp(xs, *zip(*pts))):
            d.ellipse([px - r, py - r, px + r, py + r], fill=INK)
        T(x0 * q4, base - 10 * q4, "Share of homes in budget", 21, 450, MUTED, "ls")
        cx, cy = X(t), Y(share); r = 11 * q4
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=YELLOW, outline=INK, width=4 * q4)
        T(min(max(cx, 92 * q4), 992 * q4), cy - 19 * q4, f"{share * 100:.0f}%", 32, 700, an="ms", stroke_width=5 * q4, stroke_fill=PAPER)
        for q in range(2011, 2026, 2):
            T(X(q), base + 9 * q4, str(q), 22, 450, MUTED, "ma")
        im.paste(s.resize((W, 180), Image.Resampling.LANCZOS), (0, top))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=int, default=300_000); ap.add_argument("--preview"); a = ap.parse_args()
    p = Painter(a.budget)
    if a.preview:
        sheet = Image.new("RGB", (W * 3 // 2, H // 2))
        for i, t in enumerate((2010.6, 2013.0, 2025.9)):
            sheet.paste(p.frame(t).resize((W // 2, H // 2), Image.Resampling.LANCZOS), (i * W // 2, 0))
        sheet.save(a.preview); return
    out = ROOT / "plots/posters" / f"tide_{a.budget // 1000}k.mp4"
    n = int((T1 - T0) * 12 * PER_MONTH)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    first = p.frame(T0).tobytes()
    for _ in range(FPS): ff.stdin.write(first)
    for i in range(1, n + 1):
        im = p.frame(T0 + (T1 - T0) * i / n); ff.stdin.write(im.tobytes())
    for _ in range(FPS * 3): ff.stdin.write(im.tobytes())
    ff.stdin.close(); assert ff.wait() == 0
    im.save(ROOT / "plots/posters" / f"tide_{a.budget // 1000}k_end.png")
    print("saved", out)


if __name__ == "__main__":
    main()
