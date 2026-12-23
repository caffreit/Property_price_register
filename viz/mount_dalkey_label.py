"""Add title and labels to the Blender render: python -m viz.mount_dalkey_label DIR/render.png

Writes plots/posters/mount_dalkey.png and mount_eadair.png, each with a smaller _share.jpg.
"""
import json
import sys
from PIL import Image, ImageDraw
from viz.style import INK, MUTED, ROOT, font

TITLES = {"mount_dalkey": ("Mount Dalkey", "Dublin, if house prices were hills. Howth is a hair taller."),
          "mount_eadair": ("Mount Éadair", "Dublin, if house prices were hills. Howth, or Binn Éadair, is the highest.")}

SHOW = {"Dalkey": 300, "Howth": 280, "Malahide": 230, "Foxrock": 260, "Ballsbridge": 205, "Clontarf": 55, "Castleknock": 230,
        "Tallaght": 220, "Finglas": 330, "Rathgar": 470, "City centre": 22}


def eur(v):
    return f"€{v / 1e6:.2f}m" if v >= 995_000 else f"€{round(v / 5000) * 5}k"


def poster(src, name):
    title, sub = TITLES[name]
    im = Image.open(src).convert("RGB"); W, H = im.size; k = W / 3000; d = ImageDraw.Draw(im)
    lab = json.load(open(src.replace(".png", ".json")))
    t = lambda xy, s, size, w=400, disp=False, fill=INK, anchor="la": d.text((xy[0] * k, xy[1] * k), s, font=font(int(size * k), w, disp), fill=fill, anchor=anchor)
    t((170, 150), title, 330, 800, True)
    t((180, 540), sub, 92 if len(sub) < 65 else 76, 500)
    f = font(int(56 * k), 650); g = font(int(50 * k), 450)
    halo = dict(stroke_width=int(9 * k), stroke_fill="#DCE5E7")
    pins = [(n, lab[n], lab[n]["x"] * W, lab[n]["y"] * H, up * k) for n, up in SHOW.items() if not lab[n]["hidden"]]
    for n, q, x, y, up in pins:  # every line first, so no line can cross a name
        y1 = y - up
        d.line([(x, y), (x, y1)], fill=INK, width=max(1, int(4 * k))); r = 9 * k; d.ellipse([x - r, y - r, x + r, y + r], fill=INK)
    for n, q, x, y, up in pins:
        y1 = y - up
        d.text((x, y1 - 66 * k), n, font=f, fill=INK, anchor="mb", **halo); d.text((x, y1 - 12 * k), eur(q["summit"]), font=g, fill=INK, anchor="mb", **halo)
    n = json.load(open(src.rsplit("/", 1)[0] + "/meta.json"))["n"]
    t((180, 3430), "The higher the ground, the dearer the homes. Height starts at €250,000; contour lines every €50,000.", 54, 500)
    t((180, 3510), "Labels show the typical price at each marker. White areas had too few sales to count.", 54)
    t((180, 3605), f"{n:,} full-price sales, 2024 and 2025. Source: Property Price Register; locations from OpenStreetMap and planning data.", 42, fill=MUTED)
    out = ROOT / "plots/posters" / name
    im.save(f"{out}.png", dpi=(300, 300)); im.resize((1440, 1800), Image.Resampling.LANCZOS).save(f"{out}_share.jpg", quality=92)


if __name__ == "__main__":
    for name in TITLES:
        poster(sys.argv[1], name)
