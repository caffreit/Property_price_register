"""Infographic versions of the article's plots: one card, one point. python -m viz.article [name ...]

Prices are full-market sales of single homes, with 13.5% VAT added back to new builds. The register file ends on
18 December 2026, so prices run to 2026 but anything that compares yearly totals stops at 2025.
"""
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import gaussian_kde

from geo.properties import add_property_id
from ppr.data_loader import load_ppr_data
from viz.style import font
from viz.warm import INK, MUTED, PAPER, ROOT, writer

Q, N, SAND = 4, 1080, "#D9D2C4"
# From the personal site. Yellow is money or the highlight, garnet is cost or loss, emerald is the good old days.
# Garnet and emerald look alike to red-green colour-blind readers, so no card relies on telling them apart.
SUN, GARNET, EMERALD = "#F4CA16", "#B4304C", "#0A5C36"
DATA = ROOT / "assets/data"
OUT = ROOT / "plots/infographics"
SRC = "Property Price Register"
SPAN = f"{SRC}, January 2010 to 18 December 2026."
CARDS = {}


def R(*a):
    return [v * Q for v in a]


def k(v):
    return f"€{v / 1000:.0f}k"


def card(title, sub, foot, h=N):
    """Wrap a draw function: it gets the ImageDraw, the text writer and the y where free space starts."""
    def deco(fn):
        def run(s):
            im = Image.new("RGB", (N * Q, h * Q), PAPER); d = ImageDraw.Draw(im); T = writer(d, Q)
            for i, t in enumerate(title): T(60, 44 + i * 84, t, 82, 800, True)
            y = 62 + len(title) * 84
            lines = sub(s) if callable(sub) else sub
            for t, z, w in [(t, 31, 500) for t in lines] + [(t, 20, 400) for t in foot]: assert 63 + font(z * Q, w).getlength(t) / Q < N - 20, f"too wide: {t}"
            for i, t in enumerate(lines): T(63, y + i * 40, t, 31, 500)
            for i, t in enumerate(foot): T(63, h - 40 - 28 * (len(foot) - i), t, 20, fill=MUTED)
            fn(s, d, T); OUT.mkdir(exist_ok=True)
            im.resize((N * 2, h * 2), Image.Resampling.LANCZOS).save(OUT / f"{fn.__name__}.png"); print("saved", fn.__name__)
        CARDS[fn.__name__] = run
        return fn
    return deco


def house(d, x, base, w, h, fill=INK, win=PAPER, detail=True):
    """A house h tall including its roof, standing on base."""
    roof = min(w * .5, h * .45); top = base - h + roof
    d.rectangle(R(x + w * .72, base - h + roof * .1, x + w * .84, top), fill=fill)
    d.polygon(R(x - w * .07, top, x + w / 2, base - h, x + w * 1.07, top), fill=fill)
    d.rectangle(R(x, top - .5, x + w, base), fill=fill)
    if detail:
        d.rectangle(R(x + w * .39, base - w * .38, x + w * .61, base), fill=win)
        for y in np.arange(top + w * .14, base - w * .62, w * .42):
            for q in (.16, .60): d.rectangle(R(x + w * q, y, x + w * (q + .24), y + w * .24), fill=win)


def coins(d, x, base, w, n, t=15):
    """n coins in a stack, seen from slightly above."""
    e = w * .13
    for i in range(n):
        y = base - e - i * t
        d.ellipse(R(x, y - e, x + w, y + e), fill=SUN, outline=INK, width=2 * Q)
        d.rectangle(R(x, y - t, x + w, y), fill=SUN); d.line(R(x + 1, y - t, x + 1, y), fill=INK, width=2 * Q); d.line(R(x + w - 1, y - t, x + w - 1, y), fill=INK, width=2 * Q)
        d.ellipse(R(x, y - t - e, x + w, y - t + e), fill=SUN, outline=INK, width=2 * Q)
    return base - 2 * e - n * t


def person(d, cx, base, h, fill=INK):
    r = h * .15; w = h * .23
    d.ellipse(R(cx - r, base - h, cx + r, base - h + 2 * r), fill=fill)
    d.rounded_rectangle(R(cx - w, base - h + 2 * r + h * .04, cx + w, base - h * .28), round(w * .75 * Q), fill=fill)
    d.rectangle(R(cx - w * .62, base - h * .45, cx - w * .08, base), fill=fill); d.rectangle(R(cx + w * .08, base - h * .45, cx + w * .62, base), fill=fill)


def ground(d, y, x0=56, x1=1024):
    d.rectangle(R(x0, y, x1, y + 3), fill=INK)


def tiers(s):
    return s.groupby("year").paid.quantile([.1, .5, .9]).unstack()


def to_100(v):
    n = np.floor(v).astype(int); n[np.argsort(n - v)[:100 - n.sum()]] += 1
    return n


def ten(d, T, n, base, t, left, right):
    """Ten people in a row, each under a stack of n coins."""
    print(n)
    for i, v in enumerate(n):
        x = 66 + i * 96; top = coins(d, x, base, 80, v, t) if v else base - 4
        T(x + 40, top - 10, f"€{v}", 32 if i < 9 else 40, 700, an="ms"); person(d, x + 40, base + 104, 90)
    T(66, base + 113, left, 22, 500, fill=MUTED); T(1010, base + 113, right, 22, 500, fill=MUTED, an="ra")


def shares(s, yr=2026):
    """Euros out of every 100 spent by each tenth of buyers, rounded so they still add to 100."""
    p = np.sort(s[s.year == yr].paid.to_numpy()); return to_100(np.array([q.sum() for q in np.array_split(p, 10)]) / p.sum() * 100)


@card(["Ten buyers, €100"], lambda s: ["Line up ten home buyers, cheapest home to dearest.", f"For every €100 spent, the last one spends €{shares(s)[-1]}. The first spends €{shares(s)[0]}."],
      ["One coin is €1 of every €100 spent on homes in 2026. Each person stands for a tenth of buyers.", f"This is what was paid, not what people own. {SRC}, 1 January to 18 December 2026."])
def ten_buyers(s, d, T):
    ten(d, T, shares(s), 815, 17, "Cheapest homes", "Dearest homes")


def wealth_tenths(year=2023):
    c = pd.read_csv(DATA / "cso_cumulative_wealth_hfc2057.csv"); c = c[c.year == year].set_index("percentile").cumulative_share_pct
    v = np.diff(c.loc[range(0, 101, 10)].to_numpy()).clip(0)  # the poorest tenth owes slightly more than it owns
    return to_100(v / v.sum() * 100)


@card(["Ten households, €100"], lambda s: (lambda n: [f"Share out Ireland’s wealth as €100. The richest household gets €{n[-1]}.", f"The poorer five share €{n[:5].sum()}. Two of them get nothing."])(wealth_tenths()),
      ["One coin is €1 of every €100 of net wealth: what people own minus what they owe. Each person is a tenth", "of households. CSO Household Finance and Consumption Survey 2023, table HFC2057."])
def ten_households(s, d, T):
    ten(d, T, wealth_tenths(), 815, 9.8, "Least wealth", "Most wealth")


def bricks_data():
    w = pd.read_csv(DATA / "ecb_household_wealth_ie.csv"); w = w[w.group == "all"].pivot(index="quarter", columns="item", values="eur_million") / 1e3
    return w.iloc[[0, -1]]


@card(["Three times the wealth,", "still two-thirds bricks"], lambda s: (lambda w: [f"Irish households were worth €{w.net_wealth.iloc[0]:,.0f} billion in 2013 and €{w.net_wealth.iloc[1]:,.0f} billion", f"in 2026. Homes were {w.housing.iloc[0] / w.net_wealth.iloc[0] * 100:.0f}% of it then, and {w.housing.iloc[1] / w.net_wealth.iloc[1] * 100:.0f}% now."])(bricks_data()),
      ["One brick is €10 billion of net wealth. Homes are before mortgages; all debts come off the yellow.", "Not adjusted for inflation. ECB Distributional Wealth Accounts, second quarters of 2013 and 2026."])
def bricks(s, d, T):
    w = bricks_data(); print(w); base, bw, bh, per = 905, 40, 32, 10
    for j, (q, r) in enumerate(w.iterrows()):
        x0 = 70 + j * 400; n, m = round(r.net_wealth / 10), round(r.housing / 10)
        for i in range(n):
            x, y = x0 + (i % per) * bw * .9, base - (i // per + 1) * bh
            d.rounded_rectangle(R(x, y + 2, x + bw * .9 - 3, y + bh - 1), 3 * Q, fill=GARNET if i < m else SUN)
        T(x0, base + 14, q[:4], 34, 800, True)
        if j:
            x = x0 + per * bw * .9 + 18; h = m / per * bh; top = -(-n // per) * bh
            T(x, base - h / 2 - 18, "Homes", 30, 700, an="lm"); T(x, base - h / 2 + 18, f"€{r.housing:,.0f}bn", 26, 500, an="lm")
            T(x, base - (h + top) / 2 - 18, "Everything else", 26, 700, an="lm"); T(x, base - (h + top) / 2 + 14, f"€{r.net_wealth - r.housing:,.0f}bn", 26, 500, an="lm")
    ground(d, base)


def mortgage():
    m = pd.read_csv(DATA / "mortgage_affordability.csv").set_index("year"); m["bite"] = m.initialMonthlyPayment * 12 / m.annualWage
    return m


def burden(m, start, term=25):
    """Share of the average wage taken by the mortgage each year, re-priced at each year's rate. Deposit is one year's pay."""
    loan, out = m.housePrice[start] - m.annualWage[start], []
    for t in range(min(term, m.index.max() - start + 1)):
        r, k = m.initialRatePct[start + t] / 1200, (term - t) * 12; pay = loan * r / (1 - (1 + r) ** -k); out.append(pay * 12 / m.annualWage[start + t])
        loan = loan * (1 + r) ** 12 - pay * ((1 + r) ** 12 - 1) / r
    return np.array(out)


@card(["Dearer house,", "same bite"], lambda s: (lambda m: [f"Prices outran pay, but mortgage rates fell from {m.initialRatePct[1980]:.0f}% to {m.initialRatePct[2024]:.0f}%.", "The first year’s repayments still take about half a wage."])(mortgage()),
      ["One average gross wage, 25-year loan, one year’s pay as deposit. In between, it swung from 23% (1988)", "to 66% (2007). 2024 price and wage are estimates. CSO, Central Bank of Ireland, author’s model."])
def same_bite(s, d, T):
    m = mortgage(); print(m.loc[[1980, 2024], ["priceToWage", "initialRatePct", "bite"]])
    for j, y in enumerate((1980, 2024)):
        x0 = 63 + j * 500; r = m.loc[y]; T(x0, 345, str(y), 46, 800, True)
        T(x0, 412, f"Price: {r.priceToWage:.1f} years’ pay", 28, 700)
        for i in range(int(np.ceil(r.priceToWage))):
            x, y1, f = x0 + (i % 5) * 86, 462 + i // 5 * 92, min(1, r.priceToWage - i)
            d.rounded_rectangle(R(x, y1, x + 74, y1 + 78), 8 * Q, fill=SAND if f < 1 else SUN)
            if f < 1: d.rounded_rectangle(R(x, y1, x + 74 * f, y1 + 78), 8 * Q, fill=SUN)
            d.rounded_rectangle(R(x, y1, x + 74, y1 + 78), 8 * Q, outline=INK, width=2 * Q); d.line(R(x, y1 + 20, x + 74, y1 + 20), fill=INK, width=2 * Q)
            for q in (20, 54): d.line(R(x + q, y1 - 6, x + q, y1 + 8), fill=INK, width=4 * Q)
        T(x0, 690, "First year’s mortgage", 28, 700); w = 418
        d.rounded_rectangle(R(x0, 740, x0 + w, 840), 10 * Q, fill=SAND); d.rounded_rectangle(R(x0, 740, x0 + w * r.bite, 840), 10 * Q, fill=GARNET, corners=(True, False, False, True))
        d.rounded_rectangle(R(x0, 740, x0 + w, 840), 10 * Q, outline=INK, width=2 * Q)
        T(x0 + 18, 790, f"{r.bite * 100:.0f}%", 44, 700, fill=PAPER, an="lm"); T(x0 + w - 16, 790, "left over", 24, 500, an="rm"); T(x0, 852, "of one year’s pay", 24, 500, fill=MUTED)


@card(["Pay rises used to", "eat the mortgage"], lambda s: (lambda a, b: [f"In ten years, a 1980 buyer’s mortgage fell from {a[0] * 100:.0f}% of pay to {a[10] * 100:.0f}%.", f"A 2007 buyer’s only fell from {b[0] * 100:.0f}% to {b[10] * 100:.0f}%."])(*[burden(mortgage(), y) for y in (1980, 2007)]),
      ["Each bar is one year’s average gross pay; the coloured part is the mortgage. 25-year variable-rate loan,", "one year’s pay as deposit. Wages after 2015 are estimates. CSO, Central Bank of Ireland, author’s model."])
def melted(s, d, T):
    m = mortgage()
    for j, (y, c) in enumerate(((1980, EMERALD), (2007, GARNET))):
        v = burden(m, y)[:18]; base = 610 + j * 315; h = 235; print(y, v.round(2)); T(63, base - h - 44, f"Bought in {y}", 28, 700)
        for i, q in enumerate(v):
            x, hot = 63 + i * 53.2, i in (0, 10)
            d.rounded_rectangle(R(x, base - h, x + 45, base), 5 * Q, fill=SAND); d.rounded_rectangle(R(x, base - h * q, x + 45, base), 5 * Q, fill=c)
            if hot: T(x + 22, base - h * q - 7, f"{q * 100:.0f}%", 24, 700, an="ms")
            if j and i in (0, 5, 10, 15): T(x + 22 if i else 63, base + 10, "First year" if i == 0 else f"Year {i}", 20, 500, fill=MUTED, an="ma" if i else "la")


@card(["The street that grew"], lambda s: (lambda m: [f"The middle-priced home sold for {k(m[2013])} in 2013.", f"In 2026 it was {k(m[2026])}, {m[2026] / m[2013]:.1f} times as much."])(s.groupby("year").paid.median()),
      ["House height is the median price paid that year. Not adjusted for inflation.", SPAN])
def street(s, d, T):
    m = s.groupby("year").paid.median(); base = 920; print(m)
    for i, (y, v) in enumerate(m.items()):
        x, hot = 64 + i * 56.5, y in (2013, 2026); h = v / m.max() * 560
        house(d, x, base, 45, h, {2013: SUN, 2026: GARNET}.get(y, INK), INK if y == 2013 else SUN)
        T(x + 22, base + 14, f"’{y % 100}", 24, 700 if hot else 500, an="ma")
        if y in (2010, 2013, 2026): T(x + 22 if y != 2026 else x + 49, base - h - (34 if y == 2013 else 12), k(v), 30 if hot else 24, 700, an="ms" if y != 2026 else "rs")
    ground(d, base)


def under(s):
    return s.paid.lt(200_000).groupby(s.year).mean()


@card(["Under €200k? Good luck"], lambda s: [f"In 2013, {under(s)[2013] * 100:.0f}% of homes sold for under €200,000.", f"In 2026, {under(s)[2026] * 100:.0f}% did."],
      ["Each house is one in twenty of that year’s sales. Green sold for under €200,000. Not adjusted for inflation.", SPAN])
def under_200k(s, d, T):
    u = under(s); print(u); base = 925
    for i, (y, v) in enumerate(u.items()):
        x, n, hot = 60 + i * 57, round(v * 20), y in (2013, 2026)
        for j in range(20):
            if hot and j == n: continue
            on = j < n; house(d, x + 7, base - j * 30, 32, 25, EMERALD if on else SAND, detail=False)
            if on: d.rectangle(R(x + 19.5, base - j * 30 - 9, x + 26.5, base - j * 30), fill=SUN)
        T(x + 23, base + 12, f"’{y % 100}", 24, 700 if hot else 500, an="ma")
        if hot: T(x + 23, base - n * 30 - 2, f"{v * 100:.0f}%", 27, 700, an="ms")


def bill(s):
    return s[s.year.isin((2019, 2025))].groupby("year").paid.agg(["size", "sum"])


@card(["Barely more homes,", "€9 billion more"], lambda s: (lambda b: [f"Ireland sold {(b['size'][2025] / b['size'][2019] - 1) * 100:.0f}% more homes in 2025 than in 2019.", f"The total bill was {(b['sum'][2025] / b['sum'][2019] - 1) * 100:.0f}% higher."])(bill(s)),
      ["One house is 1,000 homes sold. One coin is €500 million. Full-price, single-home sales only.", f"Not adjusted for inflation. {SRC}, 2019 and 2025."])
def same_homes(s, d, T):
    b = bill(s)
    for j, y in enumerate((2019, 2025)):
        n, v = b.loc[y]; n = int(n); x0 = 63 + j * 500; print(y, n, v)
        T(x0, 345, str(y), 46, 800, True)
        for i in range(round(n / 1000)): house(d, x0 + (i % 13) * 34, 446 + i // 13 * 36, 25, 28, detail=False)
        T(x0, 604, f"{round(n, -2):,} homes", 32, 700)
        c = round(v / 5e8); per = 14; cols = -(-c // per)
        for i in range(cols): coins(d, x0 + i * 100, 893, 86, min(per, c - i * per), 13)
        T(x0, 910, f"€{v / 1e9:.1f} billion", 32, 700)


@card(["The new-home gap"], lambda s: (lambda g: ["In 2010 a new home cost the same as a second-hand one.", f"In 2026 it cost {k(g[True][2026] - g[False][2026])} more."])(s.groupby(["year", "new"]).paid.median().unstack()),
      ["Median price paid each year. The register lists new homes without VAT, so 13.5% is added here.", f"New homes may differ in size and location. {SPAN}"])
def new_gap(s, d, T):
    g = s.groupby(["year", "new"]).paid.median().unstack(); print(g); X = lambda y: 90 + (y - 2010) * 47; Y = lambda v: 930 - v / 480_000 * 610
    yr = g.index.to_numpy(); a, b = g[True].to_numpy(), g[False].to_numpy()
    fine = np.linspace(2010, 2026, 1601); fa, fb = np.interp(fine, yr, a), np.interp(fine, yr, b)
    for p, q, u, v, m, n in zip(fine, fine[1:], fa, fa[1:], fb, fb[1:]):
        if u >= m: d.polygon(R(X(p), Y(u), X(q) + .3, Y(v), X(q) + .3, Y(n), X(p), Y(m)), fill=GARNET)
    for v, w in ((a, 7), (b, 4)): d.line([c for y, z in zip(yr, v) for c in R(X(y), Y(z))], fill=INK, width=w * Q, joint="curve")
    x = X(2026)
    for v, r in ((a[-1], 10), (b[-1], 8)): d.ellipse(R(x - r, Y(v) - r, x + r, Y(v) + r), fill=INK)
    d.ellipse(R(X(2010) - 10, Y(a[0]) - 10, X(2010) + 10, Y(a[0]) + 10), fill=INK)
    T(x + 24, Y(a[-1]) - 16, "New", 28, 700, an="lm"); T(x + 24, Y(a[-1]) + 18, k(a[-1]), 28, 700, an="lm")
    T(x + 24, Y(b[-1]) - 16, "Second-hand", 24, 500, an="lm"); T(x + 24, Y(b[-1]) + 18, k(b[-1]), 28, 500, an="lm")
    T(X(2010) - 10, Y(a[0]) - 24, f"Both {k(a[0])}", 28, 700, an="ls")
    ground(d, 930, 80, x + 10)
    for y in (2010, 2015, 2020, 2026): T(X(y), 942, str(y), 24, 500, an="ma")


@card(["The cheaper the home,", "the deeper the hole"], ["How far prices fell below their 2010 level,", "and how long they took to climb back."],
      ["Prices at the 90th, 50th and 10th percentile of each year’s sales, not the same homes resold.", f"Not adjusted for inflation. {SPAN}"], 1350)
def hole(s, d, T):
    t = tiers(s); r = t / t.loc[2010] - 1; print(r.round(3)); X = lambda y: 330 + (y - 2010) * 42
    for i, (q, name) in enumerate(((.9, "Dear homes"), (.5, "Middle homes"), (.1, "Cheap homes"))):
        v = r[q]; low = v.min(); back = next(y for y in v.index if y > v.idxmin() and v[y] >= 0); y0 = (430, 660, 930)[i]; Y = lambda p: y0 - p * 420
        pts = [(X(y), Y(z)) for y, z in v.items() if y < back]; z0, z1 = v[back - 1], v[back]; cross = back - 1 + (0 - z0) / (z1 - z0); pts.append((X(cross), y0))
        d.rectangle(R(300, y0, 1024, y0 + 3), fill=INK)
        d.polygon([c for p in pts for c in R(*p)], fill=GARNET); d.line([c for p in pts for c in R(*p)], fill=INK, width=5 * Q, joint="curve"); d.rectangle(R(300, y0, 1024, y0 + 3), fill=INK)
        T(63, y0 - 16, name, 30, 700); T(63, y0 + 22, f"{k(t[q][2010])} in 2010", 24, 500, fill=MUTED)
        yl = v.idxmin(); T(X(yl), Y(low) + 14, f"{low * 100:.0f}%".replace("-", "−"), 38, 700, an="ma")
        T(X(back) + 4, y0 - 12, f"Back in {back}", 28, 700, an="ls" if back < 2020 else "ms")
    for y in (2010, 2015, 2020, 2026): T(X(y), 1215, str(y), 24, 500, fill=MUTED, an="ma")


@card(["Smaller rise,", "bigger money"], lambda s: (lambda a, b: [f"Since 2010, cheap homes rose {(b[.1] / a[.1] - 1) * 100:.0f}% and dear homes {(b[.9] / a[.9] - 1) * 100:.0f}%.", f"In euro, the dear home still gained {(b[.9] - a[.9]) / (b[.1] - a[.1]):.0f} times as much."])(tiers(s).loc[2010], tiers(s).loc[2026]),
      ["One coin is €10,000 of price rise. Prices at the 10th, 50th and 90th percentile of each year’s sales, not", f"the same homes resold. Not adjusted for inflation. {SRC}, 2010 and 2026 to 18 December."])
def different_money(s, d, T):
    t = tiers(s); base = 880
    for i, (q, name) in enumerate(((.1, "Cheap home"), (.5, "Middle home"), (.9, "Dear home"))):
        a, b = t[q][2010], t[q][2026]; x = 63 + i * 335; h = (80, 118, 160)[i]; w = (70, 90, 112)[i]; print(q, a, b, b - a, b / a - 1)
        house(d, x + 6, base, w, h, INK, PAPER); top = coins(d, x + 150, base, 112, round((b - a) / 1e4), 16)
        T(x + 206, top - 12, f"+{k(b - a)}", 40, 700, an="ms")
        T(x, base + 16, name, 28, 700); T(x, base + 52, f"{k(a)} to {k(b)}, +{(b / a - 1) * 100:.0f}%", 22, 500, fill=MUTED)
    ground(d, base)


@card(["Sell ten in Dublin,", "buy 26 in Longford"], ["How many homes the price of ten Dublin homes buys", "in each county. Yellow is what you gain."],
      ["Based on the median price paid in 2025 and 2026, rounded to whole homes, before tax and fees.", f"{SRC}, January 2025 to 18 December 2026."], 1350)
def dublin_buys(s, d, T):
    m = s[s.year >= 2025].groupby("County").paid.median().sort_values(); n = 10 * m["Dublin"] / m; st = 34.6; print(n.round(1))
    assert m.index[0] == "Longford" and round(n.iloc[0]) == 26, "the title is hard-coded"
    for i, (c, v) in enumerate(n.items()):
        y = 366 + i * st; hot = c in ("Longford", "Dublin"); T(186, y - 11, c, 24, 700 if hot else 500, an="rm")
        for j in range(round(v)): house(d, 206 + j * 28.5, y, 21, 24, INK if j < 10 else SUN, detail=False)
        T(206 + round(v) * 28.5 + 6, y - 11, str(round(v)), 24, 700 if hot else 500, an="lm")


@card(["The whole market moved"], lambda s: (lambda q: [f"In 2013 the middle half of homes sold for {k(q[.25][2013])} to {k(q[.75][2013])}.", f"In 2026 it was {k(q[.25][2026])} to {k(q[.75][2026])}. The two don’t even overlap."])(s.groupby("year").paid.quantile([.25, .75]).unstack()),
      ["Each hill is one year’s sales by price. Yellow is the middle half. Sales above €1 million are off the chart.", f"Not adjusted for inflation. {SPAN}"], 1350)
def unstuck(s, d, T):
    xs = np.linspace(0, 1_000_000, 700); X = lambda v: 130 + v / 1_000_000 * 890; hs = {}
    for y, g in s.groupby("year"): hs[y] = gaussian_kde(g.paid[g.paid < 1.2e6].sample(12_000, random_state=1), .13)(xs) * (g.paid < 1.2e6).mean()
    top = max(h.max() for h in hs.values()); qs = s.groupby("year").paid.quantile([.25, .75]).unstack(); print(qs)
    for i, (y, h) in enumerate(hs.items()):
        base = 440 + i * 47.4; ys = base - h / top * 125; pts = list(zip(X(xs), ys)); lo, hi = qs.loc[y]
        d.polygon([c for p in [(X(0), base), *pts, (X(1e6), base)] for c in R(*p)], fill=SAND)
        mid = [p for p, v in zip(pts, xs) if lo <= v <= hi]; d.polygon([c for p in [(mid[0][0], base), *mid, (mid[-1][0], base)] for c in R(*p)], fill=SUN)
        d.line([c for p in pts for c in R(*p)], fill=INK, width=3 * Q, joint="curve")
        T(112, base, str(y), 24, 700 if y in (2013, 2026) else 500, an="rs")
    for v in (0, 250, 500, 750, 1000): T(X(v * 1000), 1212, "€0" if v == 0 else "€1m" if v == 1000 else f"€{v}k", 22, 500, fill=MUTED, an="ma" if v < 1000 else "ra")


def savings():
    return pd.read_csv(DATA / "cso_household_saving_isq04.csv").set_index("year").saving_eur_million / 1e3


@card(["Savings outran", "the housing bill"], lambda s: (lambda v, b: ["In 2018 and 2019, homes sold for more than Ireland saved.", f"In 2025, savings were €{v[2025] - b[2025]:.0f} billion ahead."])(savings(), s.attrs["all_sales"]),
      ["One coin is €1 billion of household saving in the year. The house is the price of every home sold that year.", "The two are not the same pot: a buyer’s money goes to a seller, and much of it is borrowed.", f"CSO table ISQ04, as revised in 2026; {SRC}, all sales, VAT added to new homes."])
def savings_eater(s, d, T):
    v, b = savings(), s.attrs["all_sales"]; base = 885; print(pd.DataFrame(dict(saved=v, sold=b)).round(1))
    for i, y in enumerate(v.index):
        x, hot = 62 + i * 60.5, y in (2018, 2019, 2025); coins(d, x, base, 50, round(v[y]), 13)
        house(d, x + 9, base, 32, b[y] * 13 + 6, GARNET, PAPER)
        T(x + 25, base + 12, f"’{y % 100}", 24, 700 if hot else 500, an="ma")
    T(1020, base - v[2025] * 13 - 66, f"€{v[2025]:.0f}bn saved", 28, 700, an="rs"); T(1020, base - v[2025] * 13 - 34, f"€{b[2025]:.0f}bn of homes", 28, 700, fill=GARNET, an="rs")
    x = 62 + 9 * 60.5 + 50; T(x, base - b[2019] * 13 - 58, f"€{v[2019]:.0f}bn saved in ’19", 24, 700, an="rs"); T(x, base - b[2019] * 13 - 28, f"€{b[2019]:.0f}bn of homes", 24, 700, fill=GARNET, an="rs")


def wealth_split():
    w = pd.read_csv(DATA / "ecb_household_wealth_ie.csv"); w = w[w["item"] == "net_wealth"].pivot(index="quarter", columns="group", values="eur_million").iloc[[0, -1]]
    return [to_100(np.array([r.bottom_half, r["all"] - r.bottom_half - r.D10, r.D10]) / r["all"] * 100) for _, r in w.iterrows()]


@card(["The poorer half", "got a foothold"], lambda s: (lambda a, b: [f"In 2013 they held €{a[0]} of every €100 of Ireland’s wealth. Now it’s €{b[0]}.", f"The richest tenth slipped from €{a[2]} to €{b[2]}."])(*wealth_split()),
      ["One coin is €1 of every €100 of net wealth: what households own minus what they owe. 2013 was the bottom", "of the crash, when many owed more than their home was worth. ECB Distributional Wealth Accounts,", "second quarters of 2013 and 2026."])
def poorer_half(s, d, T):
    base = 865
    for j, (y, n) in enumerate(zip((2013, 2026), wealth_split())):
        x0 = 63 + j * 500; print(y, n); T(x0, 345, str(y), 46, 800, True)
        for i, (v, a, b) in enumerate(zip(n, ("Poorer", "Next four", "Richest"), ("half", "tenths", "tenth"))):
            x = x0 + i * 152; top = coins(d, x, base, 118, v, 6.6); T(x + 59, top - 10, f"€{v}", 40 if i == 0 else 30, 700, an="ms")
            for q, t in enumerate((a, b)): T(x + 59, base + 14 + q * 28, t, 24, 700 if i == 0 else 500, an="ma")


@card(["Homes tripled in value.", "The debt didn’t grow."], lambda s: (lambda a, b: [f"In 2013, mortgages came to {a.mortgages / a.housing * 100:.0f}% of what Ireland’s homes were worth.", f"Now it’s {b.mortgages / b.housing * 100:.0f}%. The rest belongs to the owners."])(*[r for _, r in bricks_data().iterrows()]),
      ["One brick is €10 billion of household property. Red is owed on mortgages, yellow is the owners’ share.", "Debt fell to €104 billion in 2021 and has risen since. Not adjusted for inflation.", "ECB Distributional Wealth Accounts, second quarters of 2013 and 2026."])
def debt_flat(s, d, T):
    base, bw, bh, per = 880, 40, 38, 10
    for j, (q, r) in enumerate(bricks_data().iterrows()):
        x0 = 70 + j * 400; n, m = round(r.housing / 10), round(r.mortgages / 10); print(q, r.housing, r.mortgages, n, m)
        for i in range(n):
            x, y = x0 + (i % per) * bw * .9, base - (i // per + 1) * bh; d.rounded_rectangle(R(x, y + 2, x + bw * .9 - 3, y + bh - 1), 3 * Q, fill=GARNET if i < m else SUN)
        T(x0, base + 14, q[:4], 34, 800, True)
        if j:
            x = x0 + per * bw * .9 + 18; T(x, base - 56, "Owed", 30, 700, an="lm"); T(x, base - 22, f"€{r.mortgages:,.0f}bn", 26, 500, an="lm")
            T(x, base - 236, "Owned", 30, 700, an="lm"); T(x, base - 202, f"€{r.housing - r.mortgages:,.0f}bn", 26, 500, an="lm")
        else: T(x0, base - -(-n // per) * bh - 48, f"€{r.mortgages:,.0f}bn owed", 26, 700)
    ground(d, base)


@card(["Renters at the bottom,", "owners at the top"], ["Line up every household from least wealth to most.", "The first three tenths mostly rent. From the fifth up, nearly all own."],
      ["Each column is a tenth of households. Dark houses are owner-occupied, pale ones rented or rent-free.", "A home counts as wealth, so owning one moves you up the line. The median owner has €391,600, the median", "renter €10,200. CSO Household Finance and Consumption Survey 2023, tables HFC2060 and HFC2042."])
def front_door(s, d, T):
    o = pd.read_csv(DATA / "cso_owners_by_wealth_hfc2060.csv"); o = o[o.year == 2023].set_index("decile").owner_pct; base = 855; print(o.to_dict())
    for i, v in o.items():
        x = 70 + (i - 1) * 96
        for j in range(10): house(d, x + 8, base - j * 47, 54, 40, INK if j < round(v / 10) else SAND, SUN if j < round(v / 10) else PAPER)
        T(x + 35, base + 12, f"{int(v + .5)}%", 26, 700, an="ma")
    T(66, base + 50, "Least wealth", 22, 500, fill=MUTED); T(540, base + 50, "Share who own", 22, 700, an="ma"); T(1010, base + 50, "Most wealth", 22, 500, fill=MUTED, an="ra")


def ecb(item, group):
    w = pd.read_csv(DATA / "ecb_household_wealth_ie.csv"); w = w[(w["item"] == item) & (w.group == group)].set_index("quarter").eur_million.sort_index() / 1e3
    return w.iloc[[0, -1]].to_numpy()


def housing_split():
    a, p, q = (ecb("housing", g) for g in ("all", "bottom_half", "D10")); return [to_100(np.array([p[i], a[i] - p[i] - q[i], q[i]]) / a[i] * 100) for i in (0, 1)]


@card(["The poorer half holds", "less of the housing"], lambda s: (lambda a, b: [f"In 2013 they held {a[0]}% of its value. Now it’s {b[0]}%.", f"The richest tenth went from {a[2]}% to {b[2]}%."])(*housing_split()),
      ["One house is 1% of the value of all household property, before mortgages. Most of the shift came by 2018.", "Groups are re-ranked by net wealth each year, so some 2013 owners in negative equity have since moved up.", "ECB Distributional Wealth Accounts, second quarters of 2013 and 2026."])
def housing_shift(s, d, T):
    base = 865
    for j, (y, n) in enumerate(zip((2013, 2026), housing_split())):
        x0 = 63 + j * 500; print(y, n); T(x0, 345, str(y), 46, 800, True)
        for i, (v, a, b) in enumerate(zip(n, ("Poorer", "Next four", "Richest"), ("half", "tenths", "tenth"))):
            x = x0 + i * 152; c = GARNET if i == 0 else INK
            for h in range(v): house(d, x + 3 + h % 4 * 29, base - h // 4 * 31, 23, 25, c, detail=False)
            T(x + 57, base - -(-v // 4) * 31 - 6, f"{v}%", 40 if i == 0 else 30, 700, an="ms")
            for q, w in enumerate((a, b)): T(x + 57, base + 14 + q * 28, w, 24, 700 if i == 0 else 500, an="ma")


def poorer_gain():
    g = {k: np.diff(ecb(k, "bottom_half"))[0] for k in ("net_wealth", "housing", "mortgages")}; return np.array([g["housing"], -g["mortgages"], g["net_wealth"] - g["housing"] + g["mortgages"]])


@card(["Dearer homes, smaller", "debts, fuller pockets"], lambda s: [f"The poorer half’s wealth grew by €{poorer_gain().sum():.0f} billion between 2013 and 2026.", "Here is where it came from."],
      ["One coin is €1 billion. Homes include any bought, as well as price rises. Savings and other is mostly deposits,", "and includes paying off other loans. People move between groups, so this is not the same households", "throughout. ECB Distributional Wealth Accounts, second quarters of 2013 and 2026."])
def poorer_why(s, d, T):
    g = poorer_gain(); print(g, np.diff(ecb("deposits", "bottom_half"))); base = 865
    for i, (v, a) in enumerate(zip(g, ("Homes worth more", "Less mortgage debt", "Savings and other"))):
        x = 63 + i * 335; top = coins(d, x + 50, base, 170, round(v), 5.6); T(x + 135, top - 12, f"+€{v:.0f}bn", 44, 700, an="ms"); T(x + 135, base + 16, a, 28, 700, an="ma")


@card(["More owners,", "fewer mortgages"], lambda s: (lambda o: [f"Homes owned with a mortgage fell from {o[2011].iloc[0] / 1e3:.0f},000 to {o[2022].iloc[0] / 1e3:.0f},000.", f"Homes owned outright rose from {o[2011].iloc[1] / 1e3:.0f},000 to {o[2022].iloc[1] / 1e3:.0f},000."])(tenure()),
      ["One house is 10,000 occupied homes. Owners still became a smaller share of all households, down from", "70% to 66%, because renting grew faster. CSO Census 2011 and 2022, table FY034B."])
def fewer_mortgages(s, d, T):
    o = tenure(); print(o)
    for j, y in enumerate((2011, 2022)):
        x0 = 63 + j * 500; T(x0, 345, str(y), 46, 800, True)
        for q, (c, a, y0) in enumerate(((GARNET, "With a mortgage", 458), (SUN, "Owned outright", 710))):
            n = o[y].iloc[q]; T(x0, y0 - 46, a, 26, 700)
            for i in range(round(n / 1e4)): house(d, x0 + i % 14 * 31.5, y0 + 26 + i // 14 * 36, 23, 28, c, detail=False)


def tenure():
    o = pd.read_csv(DATA / "cso_occupancy_fy034b.csv").pivot(index="occupancy", columns="census", values="households")
    return o.loc[["Owner occupied with loan or mortgage", "Owner occupied without loan or mortgage"]]


def ages():
    a = pd.read_csv(DATA / "cso_wealth_by_age_hfc2039.csv"); return a[a.year == 2023].pivot(index="age", columns="measure", values="value").loc[["Under 35 years", "35 - 44 years", "45 - 54 years", "55 - 64 years", "65 years and over"]]


@card(["Wealth comes with age"], lambda s: (lambda a: [f"The typical household headed by someone over 65 has {k(a.iloc[-1])}.", f"Under 35, it’s {k(a.iloc[0])}."])(ages()["Median net wealth"]),
      ["One coin is €10,000 of median net wealth: what a household owns minus what it owes. Different people at", "one moment, not one person’s life. CSO Household Finance and Consumption Survey 2023, table HFC2039."])
def age(s, d, T):
    a = ages(); print(a); base = 800
    for i, (v, n) in enumerate(zip(a["Median net wealth"], ("Under 35", "35 to 44", "45 to 54", "55 to 64", "65 and over"))):
        x = 66 + i * 196; top = coins(d, x, base, 150, round(v / 1e4), 12); T(x + 75, top - 12, k(v), 40 if i in (0, 4) else 32, 700, an="ms"); person(d, x + 75, base + 112, 98); T(x + 75, base + 124, n, 26, 700 if i in (0, 4) else 500, an="ma")


def deciles(s):
    return s.groupby("year").paid.quantile(np.arange(1, 10) / 10).unstack().rename(columns=lambda q: round(q * 10))


@card(["Cheap homes fell furthest,", "then overtook"], lambda s: (lambda r: [f"By 2013 cheap homes had lost {-r[1][2013] * 100:.0f}%; dear homes had lost {-r[9][2013] * 100:.0f}%.", f"By 2026 cheap homes were up {r[1][2026] * 100:.0f}%, dear homes {r[9][2026] * 100:.0f}%."])(deciles(s) / deciles(s).loc[2010] - 1),
      ["Change in price since 2010 at nine points from cheapest (10th percentile) to dearest (90th). Not the same", f"homes resold. Not adjusted for inflation. {SPAN}"], 1350)
def overtook(s, d, T):
    r = deciles(s) / deciles(s).loc[2010] - 1; print(r.round(2)); first = next(y for y in r.index if y > 2013 and r[1][y] > r[9][y]); assert (r[1] > r[9]).loc[first:].all()
    X = lambda y: 130 + (y - 2010) * 44; Y = lambda v: 860 - v * 510; line = lambda q, c, w: d.line([z for y, v in r[q].items() for z in R(X(y), Y(v))], fill=c, width=w * Q, joint="curve")
    for v in (-.5, .5): d.rectangle(R(130, Y(v), X(2026), Y(v) + 1.5), fill=SAND)
    for v in (-.5, 0, .5): T(118, Y(v), f"{v * 100:+.0f}%".replace("-", "−") if v else "0", 24, 500, fill=MUTED, an="rm")
    d.rectangle(R(130, Y(0), X(2026), Y(0) + 3), fill=INK)
    for q in range(2, 9): line(q, "#BDB5A5", 3)
    line(9, INK, 8); line(1, GARNET, 8)
    for q, c in ((9, INK), (1, GARNET)): d.ellipse(R(X(2026) - 10, Y(r[q][2026]) - 10, X(2026) + 10, Y(r[q][2026]) + 10), fill=c)
    for q, n, c, dy in ((1, "Cheap homes", GARNET, -8), (9, "Dear homes", INK, 14)): T(X(2026) + 20, Y(r[q][2026]) + dy - 16, n, 26, 700, fill=c, an="lm"); T(X(2026) + 20, Y(r[q][2026]) + dy + 16, f"+{r[q][2026] * 100:.0f}%", 28, 700, fill=c, an="lm")
    T(X(first) - 40, Y(r[1][first]) - 40, f"Overtook in {first}", 28, 700, an="rs"); d.line(R(X(first) - 34, Y(r[1][first]) - 44, X(first) - 6, Y(r[1][first]) - 6), fill=INK, width=3 * Q)
    for y in (2010, 2013, 2020, 2026): T(X(y), 1185, str(y), 24, 500, an="ma")


@card(["The gap opened,", "then closed"], lambda s: (lambda g: [f"In {g.idxmax()}, one dear home cost as much as {g.max():.0f} cheap ones.", f"In 2026, it cost less than {np.ceil(g[2026]):.0f}."])(gap(s)),
      ["How many homes at the 10th percentile of price add up to one at the 90th. Each house is one cheap home;", f"part of a house is part of one. {SPAN}"])
def rungs(s, d, T):
    g = gap(s); print(g.round(2)); base = 905
    for i, (y, v) in enumerate(g.items()):
        x, hot = 64 + i * 56.5, y in (g.idxmax(), 2026)
        for j in range(int(np.ceil(v))):
            b = base - j * 62; f = min(1, v - j); c = GARNET if hot else INK
            if f < 1:
                if f < .15: continue
                im = d._image; box = [int(z * Q) for z in (x - 2, b - 50 * f, x + 47, b + 1)]
                mask = Image.new("L", im.size, 0); house(ImageDraw.Draw(mask), x + 3, b, 38, 50, 255, detail=False); im.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), c), box[:2], mask.crop(box))
            else: house(d, x + 3, b, 38, 50, c, SUN)
        T(x + 22, base + 14, f"’{y % 100}", 24, 700 if hot else 500, an="ma")
        if hot or y == 2010: T(x + 22, base - (v if v % 1 >= .15 else np.floor(v)) * 62 - 9, f"{v:.1f}", 32 if hot else 26, 700, an="ms")


def gap(s):
    q = deciles(s); return q[9] / q[1]


@card(["The cheaper the home,", "the bigger the climb"], lambda s: (lambda a, b: [f"Since 2013, cheap homes have gone up {(b[1] / a[1] - 1) * 100:.0f}%.", f"Dear homes have gone up {(b[9] / a[9] - 1) * 100:.0f}%."])(deciles(s).loc[2013], deciles(s).loc[2026]),
      ["Dark is the 2013 price, yellow the rise since. Nine points from the 10th to the 90th percentile of each year’s", f"sales, not the same homes resold. Not adjusted for inflation. {SRC}, 2013 and 2026."])
def climb(s, d, T):
    a, b = deciles(s).loc[2013], deciles(s).loc[2026]; base = 865; print(pd.DataFrame(dict(a=a, b=b, pct=(b / a - 1) * 100)).round(0))
    for i, q in enumerate(a.index):
        x = 68 + i * 107; h0, h1 = a[q] / b[9] * 420, b[q] / b[9] * 420; house(d, x, base, 80, h1, SUN, INK, detail=False); d.rectangle(R(x, base - h0, x + 80, base), fill=INK)
        T(x + 40, base - h1 - 10, f"+{(b[q] / a[q] - 1) * 100:.0f}%", 30 if i in (0, 8) else 26, 700, an="ms")
        T(x + 40, base + 10, k(b[q]), 23, 700, an="ma"); T(x + 40, base + 38, k(a[q]), 23, 500, fill=MUTED, an="ma")


@card(["Cheap homes had", "the wilder ride"], ["How much prices changed each year, cheap homes to dear.", "Red fell. Yellow rose. The stronger the colour, the bigger the move."],
      ["Each row is a point in that year’s sales, from the 10th percentile (bottom) to the 90th (top). Not the same", f"homes resold. Not adjusted for inflation. {SPAN}"])
def waves(s, d, T):
    c = (deciles(s).pct_change() * 100).iloc[1:]; print(c.round(1)); hexs = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])
    for i, (y, row) in enumerate(c.iterrows()):
        for q, v in row.items():
            x, yy = 148 + i * 54, 385 + (9 - q) * 54; f = min(1, abs(v) / 18); col = tuple((hexs("#EFE9DC") * (1 - f) + hexs(GARNET if v < 0 else SUN) * f).astype(int)); d.rounded_rectangle(R(x, yy, x + 51, yy + 51), 5 * Q, fill=col)
            t = f"{v:.0f}".replace("-", "−"); T(x + 25.5, yy + 26, "0" if t == "−0" else t, 21, 700, fill=PAPER if v < -9 else INK, an="mm")
        T(x + 25.5, 880, f"’{y % 100}", 22, 500, an="ma")
    T(136, 412, "Dear", 26, 700, an="rm"); T(136, 628, "Middle", 26, 500, an="rm"); T(136, 844, "Cheap", 26, 700, an="rm"); T(148, 912, "% change on the year before", 22, 500, fill=MUTED)


def annuity(rate, months):
    """How much loan €1 a month repays."""
    r = rate / 1200; return (1 - (1 + r) ** -months) / r


@card(["Same payment,", "twice the loan"], lambda s: (lambda m: [f"In 1980, €1,000 a month repaid a loan of {k(1000 * annuity(m.initialRatePct[1980], 300))}.", f"In 2024, it repaid {k(1000 * annuity(m.initialRatePct[2024], 300))}. Prices climbed too."])(mortgage()),
      ["House height is the loan. 25-year mortgage at 14% interest in 1980 and 4% in 2024, not adjusted for inflation.", "Lower rates are one reason prices outran pay, not the only one. CSO, Central Bank, author’s model."])
def same_payment(s, d, T):
    m = mortgage(); base = 800; print(m.priceToWage[[1980, 2024]])
    for j, y in enumerate((1980, 2024)):
        x0 = 63 + j * 500; v = 1000 * annuity(m.initialRatePct[y], 300); h = v / 186_500 * 400; print(y, v)
        top = coins(d, x0, base, 110, 10, 11); T(x0 + 55, top - 10, "€1,000", 28, 700, an="ms"); T(x0 + 55, base + 14, "a month", 24, 500, an="ma")
        house(d, x0 + 160, base, 230, h, GARNET if j else INK, SUN, detail=False); T(x0 + 275, base - h * .28, k(v), 46, 700, fill=PAPER, an="mm")
        T(x0 + 275, base + 14, str(y), 34, 800, True, an="ma"); T(x0, base + 74, f"Average home: {m.priceToWage[y]:.1f} years’ pay", 26, 700)
    ground(d, base)


def dublin_rent(s):
    q = pd.DataFrame(dict(rent=pd.read_csv(DATA / "rtb_dublin_rent_ria02.csv").set_index("year").rent, price=s[s.County == "Dublin"].groupby("year").paid.median(), rate=mortgage().initialRatePct)).dropna()
    q["mortgage"] = [.9 * p / annuity(r, 360) for p, r in zip(q.price, q.rate)]; return q.loc[2010:]


@card(["The rent was dearer", "than the mortgage"], lambda s: (lambda r: [f"In 2019, average Dublin rent was €{r.rent:,.0f} a month. The mortgage on a", f"middle-priced Dublin home was €{r.mortgage:,.0f}, if you had the {k(r.price * .1)} deposit."])(dublin_rent(s).loc[2019]),
      ["Mortgage: 90% of that year’s median price over 30 years at that year’s average new rate. Owners also pay for", "upkeep and insurance, and rented homes differ from sold ones. Rent is the average of registered tenancies.", f"RTB via CSO table RIA02; {SRC}; Central Bank of Ireland."])
def rent_gap(s, d, T):
    q = dublin_rent(s); print(q.round(0)); X = lambda y: 90 + (y - 2010) * 53; Y = lambda v: 860 - v / 2200 * 500; yr = q.index.to_numpy(); fine = np.linspace(yr[0], yr[-1], 1401); a, b = (np.interp(fine, yr, q[c]) for c in ("rent", "mortgage"))
    for i in range(1400):
        if a[i] > b[i]: d.polygon(R(X(fine[i]), Y(a[i]), X(fine[i + 1]) + .3, Y(a[i + 1]), X(fine[i + 1]) + .3, Y(b[i + 1]), X(fine[i]), Y(b[i])), fill=GARNET)
    for c, w in (("rent", 7), ("mortgage", 4)): d.line([z for y, v in q[c].items() for z in R(X(y), Y(v))], fill=INK, width=w * Q, joint="curve")
    T(X(2018) - 14, Y(q.rent[2018]) - 22, "Rent", 30, 700, an="rs"); T(X(2019), Y(q.mortgage[2019]) + 20, "Mortgage", 30, 500, an="ma")
    x = X(2024); d.ellipse(R(x - 10, Y(q.rent[2024]) - 10, x + 10, Y(q.rent[2024]) + 10), fill=INK); T(x + 20, Y(q.rent[2024]) - 16, "Level in 2024", 26, 700, an="lm"); T(x + 20, Y(q.rent[2024]) + 16, f"€{q.rent[2024]:,.0f}", 26, 500, an="lm")
    ground(d, 860, 80, x + 10)
    for y in (2010, 2013, 2019, 2024): T(X(y), 872, str(y), 24, 500, an="ma")


def rail():
    r = pd.read_csv(DATA / "rail_E109.csv").dropna(subset=["stop", "actual"]); r = r[(r.scheduled != "00:00:00") & r.type.isin(["S", "D"])]
    r["late"] = (pd.to_timedelta(r.actual) - pd.to_timedelta(r.scheduled)).dt.total_seconds() / 60; return r.groupby(["order", "stop"]).late.agg(["median", "size"]).reset_index(level=0, drop=True)


@card(["Held up at Connolly"], lambda s: (lambda m: ["The 10:00 DART from Howth loses most time just before Connolly:", f"{m['Clontarf Road']:.1f} minutes late at Clontarf Road, {m['Dublin Connolly']:.1f} one stop later."])(rail()["median"]),
      ["Median minutes late on arrival, for one train (E109) on weekdays, September to November 2026.", "One train is a sample, not a verdict on the line. Irish Rail realtime feed."], 1350)
def connolly(s, d, T):
    g = rail(); print(g.round(1)); per = 95; assert g["median"].diff().idxmax() == "Dublin Connolly"
    for i, (n, r) in enumerate(g.iterrows()):
        y = 300 + i * 32.5; v = max(r["median"], 0); hot = n == "Dublin Connolly"; T(330, y, n.replace("Dublin Connolly", "Connolly").replace("Dublin Pearse", "Pearse"), 24, 700 if hot else 500, an="rm")
        d.rectangle(R(357, y - 17, 361, y + 17), fill=INK); d.ellipse(R(350, y - 9, 368, y + 9), fill=PAPER, outline=INK, width=4 * Q)
        if v * per > 4: d.rounded_rectangle(R(382, y - 12, 382 + v * per, y + 12), 4 * Q, fill=GARNET)
        T(390 + v * per, y, f"{r['median']:.1f} min".replace("-0.0", "0.0").replace("-", "−"), 22, 700 if hot else 500, an="lm")


FIFTHS = ("Poorest", "Second", "Middle", "Fourth", "Richest")


def saving_rates():
    return pd.read_csv(DATA / "cso_saving_by_income_hda2023.csv").saving_rate_pct.to_numpy()


@card(["Who does the saving?"], lambda s: (lambda v: [f"For every €100 of income, the richest fifth of households saved €{v[4]:.0f}.", f"The poorest fifth spent €{-v[0]:.0f} more than came in."])(saving_rates()),
      ["Each layer is €1 of every €100 of income after tax and benefits. Red is spending beyond that income, which", "can come from savings, loans or family. Households are ranked by income, adjusted for size. Experimental", "estimates. CSO Household Distributional Accounts 2023, a Frontier Series release."])
def who_saves(s, d, T):
    v = saving_rates(); print(v); zero, t, w = 572, 5.9, 130
    for i, (r, a) in enumerate(zip(v, FIFTHS)):
        x, n = 70 + i * 202, round(abs(r)); hot = i in (0, 4); z = 44 if hot else 32
        if r > 0:
            top = coins(d, x, zero, w, n, t); T(x + w if i == 4 else x + w / 2, top - 10, f"€{n} saved" if i == 4 else f"€{n}", z, 700, an="rs" if i == 4 else "ms"); T(x + w / 2, zero + 20, a, 28, 700 if hot else 500, an="ma"); T(x + w / 2, zero + 52, "fifth", 28, 700 if hot else 500, an="ma")
        else:
            d.rounded_rectangle(R(x, zero + 3, x + w, zero + 3 + n * t), 4 * Q, fill=GARNET)
            for j in range(1, n): d.line(R(x, zero + 3 + j * t, x + w, zero + 3 + j * t), fill=PAPER, width=Q)
            T(x if i == 0 else x + w / 2, zero + 16 + n * t, f"€{n} overspent" if i == 0 else f"€{n}", z, 700, an="la" if i == 0 else "ma"); T(x + w / 2, zero - 52, a, 28, 700 if hot else 500, an="ms"); T(x + w / 2, zero - 20, "fifth", 28, 700 if hot else 500, an="ms")
    ground(d, zero)


def runway(year=2025):
    """Share of households whose savings last at least 0, 3, 6 and 12 months, by tenure."""
    r = pd.read_csv(DATA / "cso_savings_runway_sia151.csv"); r = r[r.year == year].pivot(index="lasts", columns="tenure", values="pct")
    r = r.loc[["Less than 3 months", "3 months or more but less than 6 months", "6 months or more but less than 12 months", "12 months or more"]]
    return (r[::-1].cumsum()[::-1] / r.sum() * 100).to_numpy().T


@card(["If the pay stopped"], lambda s: (lambda o, r: [f"After three months, {o[1]:.0f}% of owners could still live off savings.", f"Among renters, only {r[1]:.0f}% could."])(*runway()),
      ["One house is 5% of households. It stays lit while savings alone could keep up the same standard of living.", "Households’ own estimates. Renters include people living rent-free.", "CSO Survey on Income and Living Conditions 2025, table SIA151."])
def pay_stops(s, d, T):
    g = runway(); print(g)
    for j, (v, name) in enumerate(zip(g, ("Owners", "Renters"))):
        x0 = 185 + j * 435; T(x0, 268, name, 36, 800, True)
        for i, p in enumerate(v):
            y = 392 + i * 142; n = round(p / 5)
            for q in range(20): house(d, x0 + q % 10 * 34, y + q // 10 * 40, 26, 32, INK if q < n else SAND, SUN if q < n else PAPER, detail=q < n)
            if i: T(x0 + 344, y + 6, f"{p:.0f}%", 32, 700, an="lm")
            if not j: T(63, y - 11, ("Payday", "After 3", "After 6", "After 12")[i], 28, 700, an="lm"); T(63, y + 21, "stops" if i == 0 else "months", 28, 500, an="lm")


def envelope(d, x, y, w, h, on):
    d.rounded_rectangle(R(x, y, x + w, y + h), 4 * Q, fill=SUN if on else SAND, outline=INK if on else None, width=2 * Q)
    d.line(R(x + 2, y + 2, x + w / 2, y + h * .58, x + w - 2, y + 2), fill=INK if on else PAPER, width=2 * Q, joint="curve")


def handed_down():
    return pd.read_csv(DATA / "cso_inheritance_itw14.csv")


@card(["Wealth runs in the family"], lambda s: (lambda h: [f"{h.received_pct.iloc[4]}% of the wealthiest fifth had inherited or been given wealth.", f"In the least wealthy fifth, it was {h.received_pct.iloc[0]}%, and far smaller sums."])(handed_down()),
      ["One envelope is a tenth of the households in that fifth. Amounts are the median for those who got any.", "What was handed down counts towards wealth, and older households have had longer to inherit.", "CSO Intergenerational Transfer of Wealth 2020, table ITW14."])
def handed_on(s, d, T):
    h = handed_down(); print(h); base = 800
    for i, r in h.iterrows():
        x, w, n = 66 + i * 198, 150, round(r.received_pct / 10); hot = i in (0, 4)
        for j in range(10): envelope(d, x + 18, base - (j + 1) * 45, w - 36, 38, j < n)
        T(x + w / 2, base - 462, f"{r.received_pct}%", 42 if hot else 32, 700, an="ms")
        T(x + w / 2, base + 12, ("Least", "Second", "Middle", "Fourth", "Most")[i] + (" wealth" if hot else ""), 25, 700 if hot else 500, an="ma"); T(x + w / 2, base + 50, f"€{r.median_eur:,}", 32, 700, an="ma")
    T(540, base + 94, "typical amount received", 22, 500, fill=MUTED, an="ma")


def owned():
    """Euros of every 100 owned, before debts: homes, business assets, life cover and private pensions, shares and the rest, deposits."""
    a = pd.read_csv(DATA / "ecb_household_assets_2026q2.csv"); a = a[a.group == "all"].set_index("item").eur_million
    v = np.array([a.housing, a.business_assets, a.life_insurance_private_pensions, a.shares_funds_companies + a.bonds + a.other_insurance, a.deposits]); return to_100(v / a.total_assets * 100)


@card(["Rich on paper"], lambda s: (lambda v: [f"Of every €100 Irish households own, €{v[4]} is in the bank.", f"€{v[0]} is in homes."])(owned()),
      ["One symbol is €1 of every €100 owned, before debts. Homes include the land under them and second homes.", "Cash, workplace pensions and the State pension are not counted.", "ECB Distributional Wealth Accounts, second quarter of 2026."])
def on_paper(s, d, T):
    v = owned(); print(v); base, bw, bh = 915, 52, 61; kind = np.repeat(range(5), v); e = np.cumsum(v)
    for i, c in enumerate(kind):
        x, y = 66 + i % 10 * bw, base - i // 10 * bh
        if c == 0: house(d, x + 4, y, 38, 46, INK, PAPER)
        else: d.ellipse(R(x + 1, y - 46, x + 47, y), fill=SUN if c == 4 else SAND, outline=INK if c == 4 else None, width=2 * Q); T(x + 24, y - 23, "€", 26, 700, fill=INK if c == 4 else MUTED, an="mm")
    for c, (n, name) in enumerate(zip(v, ("Homes", "Farm and business assets", "Life cover, own pensions", "Shares, funds, companies", "In the bank"))):
        y = base - 23 - ((e[c] - n / 2) / 10 - .5) * bh; hot = c in (0, 4)
        T(604, y, f"€{n}", 44 if hot else 30, 700, an="lm"); T(604 + (106 if hot else 66), y, name, 34 if hot else 27, 700 if hot else 500, an="lm")


def lifted():
    """Rise in net wealth from the end of 2013 to the end of 2025, split into net saving and everything else, in € billion."""
    w = pd.read_csv(DATA / "ecb_household_wealth_ie.csv"); w = w[(w["item"] == "net_wealth") & (w.group == "all")].set_index("quarter").eur_million
    n = pd.read_csv(DATA / "cso_net_saving_isa04.csv").set_index("year").net_saving_eur_million.loc[2014:2025]; assert len(n) == 12
    up = (w["2025-Q4"] - w["2013-Q4"]) / 1e3; return n.sum() / 1e3, up - n.sum() / 1e3


@card(["Most of it", "wasn’t saved up"], lambda s: (lambda a, b: [f"Irish households got €{a + b:.0f} billion richer between 2013 and 2025.", f"Saving explains about €{round(a / (a + b) * 5)} in €5. The rest is mostly dearer homes."])(*lifted()),
      ["One coin is €10 billion of net wealth, not adjusted for inflation. Saving is net of wear and tear on homes.", "The rest is what saving can’t explain, not a direct measure. Workplace pensions are not in the wealth total.", "ECB Distributional Wealth Accounts, ends of 2013 and 2025; CSO table ISA04, 2014 to 2025."])
def not_saved(s, d, T):
    a, b = lifted(); print(a, b, a / (a + b)); base = 868
    for x, v, l in ((150, a, "Money saved"), (600, b, "Rising prices and the rest")):
        top = coins(d, x, base, 230, round(v / 10), 5.6)
        if x > 200: T(x - 24, top + 40, f"€{v:.0f}bn", 56, 700, an="rm")
        else: T(x + 115, top - 12, f"€{v:.0f}bn", 56, 700, an="ms")
        T(x + 115, base + 14, l, 28, 700, an="ma")


def one_pay(s):
    """Cash one average full-time earner needs for the middle-priced home, under today's lending limits."""
    q = pd.DataFrame(dict(price=s.groupby("year").paid.median(), wage=pd.read_csv(DATA / "cso_fulltime_earnings_eha05.csv").set_index("year").fulltime_annual_earnings_eur)).dropna()
    q["loan"] = np.minimum(q.price * .9, q.wage * 4); q["cash"] = q.price - q.loan; return q


@card(["One wage won’t do it"], lambda s: (lambda q: [f"In 2013, one average full-time earner needed {k(q.cash[2013])} in cash", f"to buy the middle-priced home. In 2025, they needed {k(q.cash[2025])}."])(one_pay(s)),
      ["One brick is €5,000. The loan is 4 times gross pay or 90% of the price, whichever is less: today’s usual", "first-time buyer limits, applied to every year. Some get more. Before fees, not adjusted for inflation.", f"{SRC}; CSO table EHA05, full-time earnings; Central Bank of Ireland."])
def one_wage(s, d, T):
    q = one_pay(s); print(q.round(0)); base, bw, bh, per = 862, 48, 31, 5
    for j, y in enumerate((2013, 2019, 2025)):
        r = q.loc[y]; x0 = 66 + j * 330; n, m = round(r.price / 5e3), round(r.loan / 5e3); rows = -(-n // per)
        for i in range(n):
            x, yy = x0 + i % per * bw, base - (i // per + 1) * bh; d.rounded_rectangle(R(x, yy + 2, x + bw - 3, yy + bh - 1), 3 * Q, fill=INK if i < m else SUN)
        T(x0, base - rows * bh - 14, f"{k(r.cash)} cash", 40 if j == 2 else 32, 700, an="ls"); c = base - (m // per // 2 + .5) * bh; d.rectangle(R(x0 + 30, c - bh / 2 - 1, x0 + per * bw - 33, c + bh / 2 + 1), fill=INK); T(x0 + per * bw / 2 - 1, c, f"{k(r.loan)} loan", 30, 700, fill=PAPER, an="mm")
        T(x0, base + 12, str(y), 34, 800, True); T(x0 + per * bw - 3, base + 20, f"{k(r.price)} home", 22, 500, fill=MUTED, an="ra")
    ground(d, base)


def main():
    a = add_property_id(load_ppr_data(ROOT / "PPR-ALL/PPR-ALL.csv")); a["year"] = a.date_of_sale.dt.year
    s = a[(a["Not Full Market Price"] == "No") & ~a.is_multi & a.paid.between(5_000, 2e7)].copy()
    s["new"] = s["Description of Property"].str.contains("New|Nua")
    s.attrs["all_sales"] = a.groupby("year").paid.sum() / 1e9
    for n in sys.argv[1:] or CARDS: CARDS[n](s)


if __name__ == "__main__":
    main()
