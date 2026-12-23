"""Four square cards of small oddities in the register. python -m viz.oddities"""
import calendar
import re

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from geo.properties import load
from viz.warm import INK, MUTED, OUT, PAPER, RULE, writer

Q, N, SUN = 2, 1080, "#F2BE22"
ENDS = {w: k for k, v in {"Avenue": "AVENUE AVE AV", "Street": "STREET ST", "Road": "ROAD RD", "Drive": "DRIVE DR", "Park": "PARK PK", "Court": "COURT CT", "Close": "CLOSE CL",
        "Grove": "GROVE GR", "Lane": "LANE LN", "Square": "SQUARE SQ", "Place": "PLACE PL", "Way": "WAY", "View": "VIEW", "Green": "GREEN"}.items() for w in v.split()}


def card(name, title, sub, foot, draw):
    im = Image.new("RGB", (N * Q, N * Q), PAPER); d = ImageDraw.Draw(im); T = writer(d, Q)
    for i, s in enumerate(title): T(60, 44 + i * 84, s, 86, 800, True)
    y = 62 + len(title) * 84
    for i, s in enumerate(sub): T(63, y + i * 40, s, 31, 500)
    for i, s in enumerate(foot): T(63, 1040 - 28 * (len(foot) - i), s, 20, fill=MUTED)
    draw(d, T, lambda *a: [v * Q for v in a]); im.resize((N, N), Image.Resampling.LANCZOS).save(OUT / f"odd_{name}.png"); print("saved", name)


def ending(address):
    for part in address.upper().replace(".", "").split(",")[:3]:
        w = part.split()
        if len(w) > 1 and w[-1] in ENDS: return ENDS[w[-1]]


def main():
    d = load(); full = d[(d["Not Full Market Price"] == "No") & ~d.is_multi]
    src = "Property Price Register, January 2010 to November 2025."

    r = full[full.year >= 2024]; e = r.Address.fillna("").map(ending); g = r.paid.groupby(e).median().sort_values(ascending=False); print(g, r.paid.groupby(e).size())
    dub = r[r.County == "Dublin"].paid.groupby(e).median(); print(dub[["Avenue", "Street"]])
    def roads(dr, T, R):
        y = 330
        for n, v in g.items():
            hot = n in ("Avenue", "Street"); x1 = 210 + v / g.max() * 690; T(192, y + 16, n, 27, 700 if hot else 450, an="rm")
            dr.rounded_rectangle(R(210, y, x1, y + 32), 5 * Q, fill=SUN if hot else INK)
            for x in np.arange(224, x1 - 24, 34): dr.rectangle(R(x, y + 14.5, x + 18, y + 17.5), fill=INK if hot else PAPER)
            T(x1 + 12, y + 16, f"€{v/1000:.0f}k", 26, 700 if hot else 450, an="lm"); y += 46
    card("avenue", ["Live on an Avenue,", "not a Street"], [f"The typical Avenue home costs {g.Avenue/g.Street:.1f} times a Street one."],
         [f"Middle price, 2024 and 2025. In Dublin alone it's €{dub.Avenue/1000:.0f}k against €{dub.Street/1000:.0f}k. Many Streets are in small towns.", "Property Price Register."], roads)

    c = full.Address.fillna("").str.extract(r"^\s*(?:NO\.?\s*)?(\d{1,3})\s+[A-Za-z]", flags=re.I)[0].dropna().astype(int).value_counts().reindex(range(1, 31))
    want = (c[12] + c[14]) / 2; gap = want - c[13]; print("no 13", c[12], c[13], c[14], gap / want)
    def doors(dr, T, R):
        base, step = 930, 960 / 30
        for i, v in c.items():
            x, h = 60 + (i - 1) * step, v / c.max() * 560
            if i == 13: dr.rounded_rectangle(R(x + 1, base - want / c.max() * 560 - 2, x + step - 3, base), 6 * Q, outline=INK, width=2 * Q)
            dr.rounded_rectangle(R(x + 2, base - h, x + step - 4, base), 5 * Q, fill=SUN if i == 13 else INK, corners=(True, True, False, False)); dr.rectangle(R(x + 2, base - 5, x + step - 4, base), fill=SUN if i == 13 else INK)
            k = x + step - 11; dr.ellipse(R(k - 2.5, base - h * .45 - 2.5, k + 2.5, base - h * .45 + 2.5), fill=INK if i == 13 else SUN)
            T(x + step / 2 - 1, base - h + 20, str(i), 17, 700, fill=INK if i == 13 else PAPER, an="mm")
        dr.rectangle(R(56, base, 1024, base + 3), fill=INK)
        x = 60 + 12.5 * step; y = base - want / c.max() * 560; dr.line(R(x, y - 12, x, y - 90), fill=INK, width=3 * Q); T(x - 8, y - 134, f"About {round(gap, -1):.0f} sales short", 30, 700); T(x - 8, y - 158 + 58, "", 20)
    card("thirteen", ["The missing 13s"], ["Every sale at doors 1 to 30. Number 13 sells", f"{gap/want*100:.0f}% less often than its neighbours."],
         ["Door height is the number of sales. The outline is the average of 12 and 14. Some estates skip 13 altogether.", src], doors)

    md = d.groupby([d.date_of_sale.dt.month, d.date_of_sale.dt.day]).size(); print(md.sort_values().tail(3), md[(12, 25)])
    def year(dr, T, R):
        for m in range(1, 13):
            y = 345 + (m - 1) * 53; T(60, y, calendar.month_abbr[m], 24, 600, an="lm")
            for q in range(1, calendar.monthrange(2024, m)[1] + 1):
                v = md.get((m, q), 0); x = 140 + (q - 1) * 29.3; a = 25 * np.sqrt(v / md.max()); hot = m == 12 and 17 <= q <= 22
                if (m, q) == (12, 25): dr.ellipse(R(x - 9, y - 9, x + 9, y + 9), outline=INK, width=2 * Q)
                dr.ellipse(R(x - a, y - a, x + a, y + a), fill=SUN if hot else INK, outline=PAPER, width=Q)
        for q in (1, 10, 20, 25, 31): T(140 + (q - 1) * 29.3, 975 if q != 25 else 975, str(q), 20, 500, fill=MUTED, an="mm")
    card("christmas", ["Home for Christmas"], ["20 December is the busiest day of the year to buy.", f"In 16 years, Christmas Day has had {'one sale' if md[(12, 25)] == 1 else str(md[(12, 25)]) + ' sales'}."],
         [f"Bigger dot, more sales on that date. {len(d):,} sales. {src}"], year)

    w = d.date_of_sale.dt.day_of_week.value_counts(normalize=True).sort_index(); print(w)
    def week(dr, T, R):
        base = 920
        for i, v in w.items():
            x, h = 66 + i * 138, max(v / w.max() * 470, 3); hot = i == 4; f = SUN if hot else INK; ww = 116
            dr.rectangle(R(x, base - h, x + ww, base), fill=f)
            if v > .02:
                dr.polygon(R(x - 7, base - h, x + ww / 2, base - h - 52, x + ww + 7, base - h), fill=f); dr.rectangle(R(x + 82, base - h - 52, x + 98, base - h - 10), fill=f)
                win = PAPER if hot else SUN
                for yy in np.arange(base - h + 24, base - 100, 66):
                    for xx in (20, 66): dr.rectangle(R(x + xx, yy, x + xx + 30, yy + 38), fill=win)
                dr.rectangle(R(x + 43, base - 62, x + 73, base), fill=win)
            T(x + ww / 2, base - h - (66 if v > .02 else 12), f"{v*100:.0f}%" if v > .01 else f"{v*100:.1f}%", 32, 700, an="ms"); T(x + ww / 2, base + 14, calendar.day_abbr[i], 28, 700 if hot else 500, an="ma")
        dr.rectangle(R(56, base, 1024, base + 3), fill=INK)
    card("friday", ["Keys on a Friday"], [f"{w[4]*100:.0f}% of homes change hands on a Friday,", f"nearly twice as many as on a Monday."], [f"Share of sales by day. {len(d):,} sales. {src}"], week)


if __name__ == "__main__":
    main()
