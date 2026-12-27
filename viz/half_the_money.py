"""The smallest set of 1 km squares holding half of what was spent on homes in 2024-25."""
import numpy as np
from PIL import Image, ImageDraw

from viz.warm import INK, LEFT, MUTED, PAPER, SPAN, TOP, YELLOW, geoms, ireland, rgb, sales, save, writer

W, H = 3000, 3750


def main():
    d, total = sales(2024)
    c, r = ((d.x - LEFT) // 1000).astype(int).to_numpy(), ((TOP - d.y) // 1000).astype(int).to_numpy()
    n = int(SPAN // 1000) + 2; g = np.zeros((int(n * 1.25) + 2, n)); np.add.at(g, (r, c), d.paid.to_numpy())
    order = np.argsort(g, axis=None)[::-1]; cum = np.cumsum(g.ravel()[order]) / g.sum(); k = int(np.searchsorted(cum, .5)) + 1
    area = sum(p.area for p in geoms("data/raw/counties/tailte.geojson")) / 1e6; pct = k / area * 100
    hot = np.zeros(g.size, bool); hot[order[:k]] = True; hot = hot.reshape(g.shape); homes = hot[r, c].mean()
    dub = d.County.eq("Dublin").to_numpy() & hot[r, c]
    print(f"{k} squares of {area:,.0f} km2 = {pct:.2f}%; {homes:.0%} of sales; EUR {g.sum()/1e9:.1f}bn; Dublin share of the half {d.paid[dub].sum()/d.paid[hot[r,c]].sum():.0%}")
    light, roi, isle = ireland(W, H); sh = np.clip(light ** .9, 0, 1)[..., None]
    px = rgb(PAPER) * (1 - isle[..., None]) + rgb("#F1EDE4") * (.70 + .32 * sh) * isle[..., None]
    px = px * (1 - roi[..., None]) + rgb("#D3CCBE") * (.42 + .64 * sh) * roi[..., None]
    im = Image.fromarray((np.clip(px, 0, 1) * 255).astype("u1")); d2 = ImageDraw.Draw(im); m = W / SPAN
    lit = Image.new("L", (W * 2, H * 2)); q = ImageDraw.Draw(lit)
    for a, b in zip(*np.nonzero(hot)):
        q.rectangle([b * 2000 * m, a * 2000 * m, (b + 1) * 2000 * m, (a + 1) * 2000 * m], fill=255)
    lit = lit.resize((W, H), Image.Resampling.LANCZOS)
    im.paste(Image.new("RGB", (W, H), INK), (0, 0), lit.filter(__import__("PIL.ImageFilter", fromlist=["x"]).MaxFilter(7)))
    im.paste(Image.new("RGB", (W, H), "#F2BE22"), (0, 0), lit)
    T = writer(d2)
    T(160, 110, "Half the money", 270, 800, True)
    T(170, 440, "Half of everything spent on", 84, 500); T(170, 545, "homes in 2024 and 2025", 84, 500); T(170, 650, "went on the yellow.", 84, 500)
    s = np.sqrt(k) * 1000 * m; x, y = 170, 1080
    T(170, 880, f"{pct:.1f}%", 250, 800, True); 
    T(170, 1185, "of the land", 84, 500)
    d2.rectangle([174, 1360, 174 + s, 1360 + s], fill="#F2BE22", outline=INK, width=5)
    T(174 + s + 40, 1360 + s / 2 - 34, "All of the yellow,", 54, 500, an="lm"); T(174 + s + 40, 1360 + s / 2 + 34, "in one square", 54, 500, an="lm")
    T(170, 3500, f"€{g.sum()/1e9:.0f} billion across {len(d):,} full-price sales, counted in 1 km squares, the biggest-spending first.", 50, 500)
    T(170, 3575, f"{(total-len(d))/total:.1%} of sales couldn't be placed and are left out. Northern Ireland has its own register.", 44, fill=MUTED)
    T(170, 3638, "Property Price Register to November 2025; OpenStreetMap, planning register, National Building Control Office; relief: Copernicus.", 44, fill=MUTED)
    save(im, "half_the_money")


if __name__ == "__main__":
    main()
