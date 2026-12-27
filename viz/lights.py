"""City of lights: every sale since 2010 as a point of light on black, no base map. python -m viz.lights"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from viz.warm import LEFT, SPAN, TOP, rgb, sales, save, writer

W, H = 3000, 3750
NIGHT, PALE, DIM = "#0B0D12", "#F6EFE0", "#A29C8E"


def glow(d, left, top, span, core, blooms, gain):
    m = W / span; c, r = ((d.x - left) * m).to_numpy(), ((top - d.y) * m).to_numpy()
    ok = (c >= 0) & (c < W - 1) & (r >= 0) & (r < H - 1); c, r = c[ok], r[ok]
    v = d.rel.to_numpy()[ok]; t = np.clip((np.log(v) + .7) / 1.6, 0, 1)[:, None]    # half the usual price .. 2.5 times it
    hue = np.where(t < .5, rgb("#FF7A1F") * (1 - 2 * t) + rgb("#FFC65C") * 2 * t, rgb("#FFC65C") * (2 - 2 * t) + rgb("#E6F0FF") * (2 * t - 1))
    a = np.zeros((H, W, 3), "f4"); c0, r0 = c.astype(int), r.astype(int); fc, fr = c - c0, r - r0
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        for k in range(3):
            np.add.at(a[..., k], (r0 + dr, c0 + dc), w * hue[:, k])
    peak = 2 * np.pi * core ** 2                                                  # one lone sale has brightness 1
    def soft(s):
        return np.stack([gaussian_filter(a[..., k], s, truncate=3) for k in range(3)], -1) * peak
    x = soft(core)
    for s, w in blooms:
        x += soft(s) * w
    n = np.maximum(x.max(-1, keepdims=True), 1e-6); hi = np.quantile(n[::4, ::4], .998)
    lum = np.clip(np.log1p(gain * n) / np.log1p(gain * hi), 0, 1.15) ** .8               # log scale: farmhouses and flats both show
    col = x / n; white = np.clip((lum - .8) / .35, 0, 1) ** 2 * .7
    print("lights", len(c)); return rgb(NIGHT) + (col * (1 - white) + white) * np.minimum(lum, 1) * (1 - rgb(NIGHT)), len(c)


def main():
    d, _ = sales(); med = d.groupby("year").paid.transform("median"); d["rel"] = d.paid / med
    px, n = glow(d, LEFT, TOP, SPAN, 1.3, [(9, .5)], 4)
    im = Image.fromarray((np.clip(px, 0, 1) * 255).astype("u1")); T = writer(ImageDraw.Draw(im))
    T(160, 110, "Homes, sold", 270, 800, True, PALE); T(170, 440, "Every home sale since 2010 is one light.", 84, 500, fill=PALE); T(170, 545, "There's no map underneath.", 84, 500, fill=PALE)
    T(170, 3500, "Orange lights sold for less than usual that year, white for more.", 50, 500, fill=PALE)
    T(170, 3575, f"{n:,} full-price sales. Rural ones can be a few hundred metres out. Northern Ireland has its own register.", 44, fill=DIM)
    T(170, 3638, "Property Price Register to November 2025; locations: OpenStreetMap, planning register, National Building Control Office.", 44, fill=DIM); save(im, "lights_ireland")
    d = d[d.geo_level.isin(["house", "neighbour", "street", "estate"])]
    dub = d[d.County == "Dublin"].groupby("year").paid.median(); d = d.assign(rel=d.paid / d.year.map(dub))
    px, n = glow(d, 704_000, 752_500, 27_500, 1.7, [(12, .35)], 4)
    f = np.clip((np.arange(H) - 560) / 330, 0, 1)[:, None, None]; f = np.minimum(f, np.clip((3480 - np.arange(H)) / 220, 0, 1)[:, None, None]); f = f * f * (3 - 2 * f)
    px = rgb(NIGHT) * (1 - f) + px * f
    im = Image.fromarray((np.clip(px, 0, 1) * 255).astype("u1")); T = writer(ImageDraw.Draw(im))
    T(160, 110, "Dublin, sold", 270, 800, True, PALE); T(170, 440, "Every home sale since 2010 is one light. There's no map underneath.", 76, 500, fill=PALE)
    T(170, 3500, "Orange lights sold for less than usual for Dublin that year, white for more.", 50, 500, fill=PALE)
    T(170, 3575, f"{n:,} full-price sales. Where only the street is known, its sales share one brighter light.", 44, fill=DIM)
    T(170, 3638, "Property Price Register to November 2025; locations: OpenStreetMap, planning register, National Building Control Office.", 44, fill=DIM); save(im, "lights_dublin")


if __name__ == "__main__":
    main()
