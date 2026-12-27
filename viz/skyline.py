"""A street of houses along each rail line. Every lit window is EUR 50,000 of the typical price near that stop."""
import json

import numpy as np
from PIL import Image, ImageDraw

from viz.warm import INK, MUTED, OUT, PAPER, ROOT, TO_ITM, YELLOW, font, sales, writer

LINES = {
 "dart": ("rail", "The DART, by price", "#2E7D4F", ["Malahide", "Portmarnock", "Clongriffin", "Howth Junction and Donaghmede|Howth Junction", "Kilbarrack", "Raheny", "Harmonstown", "Killester", "Clontarf Road",
   "Dublin Connolly|Connolly", "Tara Street", "Dublin Pearse|Pearse", "Grand Canal Dock", "Lansdowne Road", "Sandymount", "Sydney Parade", "Booterstown", "Blackrock", "Seapoint", "Salthill and Monkstown|Salthill",
   "Dún Laoghaire Mallin|Dún Laoghaire", "Sandycove and Glasthule|Sandycove", "Glenageary", "Dalkey", "Killiney", "Shankill", "Woodbrook", "Bray Daly|Bray", "Greystones"]),
 "luas_green": ("tram", "The Green Line, by price", "#2E7D4F", ["Broombridge", "Cabra", "Phibsborough", "Grangegorman", "Broadstone - University|Broadstone", "Dominick", "Parnell", "O'Connell Upper", "O'Connell - GPO|O'Connell GPO", "Westmoreland", "Dawson",
   "St. Stephen's Green|St Stephen's Green", "Harcourt", "Charlemont", "Ranelagh", "Beechwood", "Cowper", "Milltown", "Windy Arbour", "Dundrum", "Balally", "Kilmacud", "Stillorgan", "Sandyford", "Central Park", "Glencairn", "The Gallops", "Leopardstown Valley",
   "Ballyogan Wood", "Carrickmines", "Laughanstown", "Cherrywood", "Bride's Glen"]),
 "luas_red": ("tram", "The Red Line, by price", "#B4304C", ["The Point", "Spencer Dock", "Mayor Square - NCI|Mayor Square", "George's Dock", "Busáras", "Abbey Street", "Jervis", "Four Courts", "Smithfield", "Museum", "Heuston", "James's", "Fatima", "Rialto", "Suir Road",
   "Goldenbridge", "Drimnagh", "Blackhorse", "Bluebell", "Kylemore", "Red Cow", "Kingswood", "Belgard", "Cookstown", "Hospital", "Tallaght"]),
}
# The other northern branch; the two meet at Howth Junction
LINES["dart_howth"] = (*LINES["dart"][:3], ["Howth", "Sutton", "Bayside"] + LINES["dart"][3][3:])
W, H, Q = 3200, 1800, 2
RADIUS = 1000


def poster(key, d):
    kind, title, colour, stops = LINES[key]; pos = json.loads((ROOT / "assets/data/stations.json").read_text())[kind]
    xy = d[["x", "y"]].to_numpy(); paid = d.paid.to_numpy(); rows = []
    for s in stops:
        k, _, short = s.partition("|"); lat, lng = pos[k]; x, y = TO_ITM.transform(lng, lat); near = np.hypot(xy[:, 0] - x, xy[:, 1] - y) < RADIUS
        rows.append((short or k, round(float(np.median(paid[near])), -3) if near.sum() >= 30 else None, int(near.sum())))
    print(key, [(n, v and round(v / 1000), c) for n, v, c in rows])
    im = Image.new("RGB", (W * Q, H * Q), PAPER); dr = ImageDraw.Draw(im); T = writer(dr, Q)
    known = [r for r in rows if r[1]]; hi, lo = max(known, key=lambda r: r[1]), min(known, key=lambda r: r[1])
    T(140, 90, title, 190, 800, True)
    T(146, 325, f"From {rows[0][0]} to {rows[-1][0]}: the typical home within 1 km of each stop. Each window is €50,000.", 58, 500)
    ground, x0, x1 = 1330, 146, W - 146; step = (x1 - x0) / len(rows); w = step * .84; top = 560; per = min(100.0, (ground - top - w * .55) / (hi[1] / 100_000))
    for i, (n, v, _) in enumerate(rows):
        cx = x0 + step * (i + .5); l, r = cx - w / 2, cx + w / 2; star = n in (hi[0], lo[0])
        if v:
            y = ground - v / 100_000 * per; roof = w * .5; wall = colour if star else INK
            R = lambda a: [q * Q for q in a]
            dr.rectangle(R([r - w * .30, y - roof * .95, r - w * .16, y]), fill=wall)
            dr.polygon(R([l - 5, y, cx, y - roof, r + 5, y]), fill=wall); dr.rectangle(R([l, y, r, ground]), fill=wall)
            for f in range(int(v // 100_000) * 2):                                                   # windows fill from the ground up, two a floor
                fl, side = divmod(f, 2); wy = ground - (fl + 1) * per + per * .2; ww = w * .25; wx = cx + (-1 if side == 0 else 1) * w * .22 - ww / 2
                dr.rectangle(R([wx, wy, wx + ww, wy + per * .56]), fill="#F2BE22")
            if v % 100_000 >= 50_000:                                                                # an odd window goes in the attic
                ay, q = y - roof * .30, w * .12; dr.ellipse(R([cx - q, ay - q, cx + q, ay + q]), fill="#F2BE22")
            T(cx, y - roof - 14, f"€{v/1e6:.2f}m" if v >= 995_000 else f"€{v/1000:.0f}k", 29 if len(rows) < 31 else 25, 700, an="ms", fill=colour if star else INK)
        else:
            T(cx, ground - 20, "too few", 22, 450, an="ms", fill=MUTED)
        dr.ellipse([(cx - 11) * Q, (ground + 23) * Q, (cx + 11) * Q, (ground + 45) * Q], fill=PAPER, outline=INK, width=5 * Q)
        f = font(38 * Q, 700 if star else 500); bb = f.getbbox(n); t = Image.new("L", (bb[2] + 8, bb[3] + 12)); ImageDraw.Draw(t).text((2, 2), n, font=f, fill=255)
        t = t.rotate(60, expand=True, resample=Image.Resampling.BICUBIC); im.paste(Image.new("RGB", t.size, colour if star else INK), (int((cx + 16) * Q - t.width), int((ground + 60) * Q)), t)
    # the track, drawn under the station dots
    dr.rectangle([x0 * Q, ground * Q, x1 * Q, (ground + 6) * Q], fill=INK)
    y = ground + 34; pts = [x0 + step * (i + .5) for i in range(len(rows))]
    for a, b in zip(pts, pts[1:]):
        dr.line([((a + 11) * Q, y * Q), ((b - 11) * Q, y * Q)], fill=colour, width=7 * Q)
    T(146, H - 72, "Middle price of full-price sales, 2024 to November 2025, VAT added to new builds. Property Price Register; OpenStreetMap, planning register, National Building Control Office.", 34, fill=MUTED)
    im = im.resize((W, H), Image.Resampling.LANCZOS); im.save(OUT / f"skyline_{key}.png"); print("saved", key, hi, lo)


if __name__ == "__main__":
    d, _ = sales(2024); d = d[d.geo_level.isin(["house", "neighbour", "street", "estate"])]
    for key in LINES:
        poster(key, d)
