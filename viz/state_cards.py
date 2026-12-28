"""More one-point cards: tax, pensions against childcare, and two on mortgages. python -m viz.state_cards [name ...]

Same look as viz/article.py, but none of these need the property register, so they run in seconds.
Tax uses the 2027 rates for a single employee under 66. Spending per head uses the 2026 estimates and April 2026 population.
"""
import sys

import numpy as np
import pandas as pd

from viz.article import CARDS, DATA, GARNET, Q, R, SAND, SUN, annuity, card, coins, ground, house, k, mortgage, person, to_100
from viz.warm import INK, MUTED, PAPER

BEFORE = set(CARDS)
PRSI = .75 * .0435 + .25 * .045  # the rate rises on 1 October 2027
USC = ((0, 12_012, .005), (12_012, 30_300, .02), (30_300, 70_044, .03), (70_044, np.inf, .08))
RATES = "Budget 2027 rates, KPMG summary."


def tax(gross):
    """Income tax, USC and PRSI for a single employee in 2027 with only the personal and employee credits."""
    income = max(0, min(gross, 46_500) * .2 + max(0, gross - 46_500) * .4 - 2 * 2_125)
    return income + sum(max(0, min(gross, b) - a) * r for a, b, r in USC) * (gross > 13_000) + gross * PRSI


def minutes(gross):
    return round(tax(gross) / gross * 480)


def clock(m):
    return f"{9 + m // 60}:{m % 60:02d}"


@card(["The taxman’s morning"], [f"On €50,000, the first {minutes(50_000)} minutes of a nine-to-five go on tax.", f"On €100,000, you work for the State until {clock(minutes(100_000))}."],
      ["The day is split the way the pay is. Red is income tax, USC and PRSI; yellow is what you keep.", f"Single employee, no pension or extra credits, eight paid hours. {RATES}"])
def taxmans_morning(s, d, T):
    for i, g in enumerate((30_000, 50_000, 100_000)):
        m = minutes(g); cx, cy, r = 200 + i * 340, 560, 142; a = lambda t: t / 2 - 90  # t in minutes after 12
        print(g, round(tax(g)), m)
        T(cx, 330, k(g), 46, 800, True, an="ma")
        box = R(cx - r, cy - r, cx + r, cy + r); d.ellipse(box, fill=SAND)
        d.pieslice(box, a(540), a(1020), fill=SUN); d.pieslice(box, a(540), a(540 + m), fill=GARNET); d.ellipse(box, outline=INK, width=6 * Q)
        for h in range(12):
            c, z = np.cos(np.radians(h * 30)), np.sin(np.radians(h * 30)); d.line(R(cx + c * (r - 16), cy + z * (r - 16), cx + c * (r - 5), cy + z * (r - 5)), fill=INK, width=4 * Q)
        for t, l, w in ((540 + m, r - 28, 6), ((540 + m) / 12, r - 68, 9)): d.line(R(cx, cy, cx + np.cos(np.radians(t * 6 - 90)) * l, cy + np.sin(np.radians(t * 6 - 90)) * l), fill=INK, width=w * Q)
        d.ellipse(R(cx - 9, cy - 9, cx + 9, cy + 9), fill=INK)
        T(cx, 735, clock(540 + m - 540), 64, 700, an="ma"); T(cx, 812, "Yours from here", 26, 500, an="ma")


@card(["Half the raise", "goes in tax"], [f"Earn over €46,500 and tax takes €{(tax(60_100) - tax(60_000)):.0f} of the next €100.", f"Over €70,044, it takes €{(tax(80_100) - tax(80_000)):.0f}."],
      ["Red is income tax, USC and PRSI on the next €100 of pay. Single employee, no pension contributions.", f"The rate on all your pay is much lower: {tax(60_000) / 600:.0f}% at €60,000. {RATES}"])
def half_the_raise(s, d, T):
    for i, (g, l) in enumerate(((40_000, "On €40,000"), (60_000, "On €60,000"), (80_000, "On €80,000"))):
        t = round(tax(g + 100) - tax(g)); x, y, w, h = 63, 372 + i * 195, 950, 124; cut = x + w * (1 - t / 100); print(g, t)
        T(x, y - 40, l, 28, 700)
        d.rounded_rectangle(R(x, y, cut - 5, y + h), 10 * Q, fill=SUN, outline=INK, width=3 * Q); d.rounded_rectangle(R(cut + 5, y, x + w, y + h), 10 * Q, fill=GARNET, outline=INK, width=3 * Q)
        T(x + 24, y + h / 2, f"€{100 - t} yours", 46, 700, an="lm"); T(x + w - 24, y + h / 2, f"€{t} tax", 40, 700, fill=PAPER, an="rm")


def payers():
    """People, income and tax in three bands of gross income, each out of 100."""
    r = pd.read_csv(DATA / "revenue_tax_by_income_2027.csv"); g = r.groupby(pd.cut(r.from_eur, [-1, 39_999, 99_999, 1e9], labels=False))[["taxpayer_units", "income_eur_million", "tax_usc_eur_million"]].sum()
    return np.array([to_100((g[c] / g[c].sum() * 100).to_numpy()) for c in g])


@card(["Thirteen people pay", "two-thirds of it"], lambda s: (lambda p: [f"Of every 100 taxpayers, the {p[0][2]} on over €100,000 pay €{p[2][2]} of every", f"€100 of income tax and USC. They earn €{p[1][2]} of every €100 too."])(payers()),
      ["Forecast for 2027. A couple taxed together counts as one, so some of the 13 are two people. PRSI and VAT", "are not included. Revenue, Ready Reckoner."], 1350)
def thirteen(s, d, T):
    p = payers(); print(p); assert p[0][2] == 13 and 65 <= p[2][2] <= 69, "the title is hard-coded"
    for j, l in enumerate(("Under €40,000", "€40,000 to €100,000", "Over €100,000")): T(63 + j * 330, 352, l, 27, 700)
    for i, (y0, l) in enumerate(((412, "people"), (712, "of €100 earned"), (952, "of €100 of tax"))):
        for j, n in enumerate(p[i]):
            x0, c = 63 + j * 330, GARNET if i == 2 else SUN
            T(x0, y0, f"{n} {l}" if i == 0 else f"€{n}", 34, 700)
            if i and not j: T(x0 + 78 if n > 9 else x0 + 60, y0 + 8, l, 25, 500, fill=MUTED)
            for q in range(n):
                x, y = x0 + q % 10 * 28, y0 + 52 + q // 10 * (36 if i == 0 else 28)
                if i == 0: person(d, x + 11, y + 32, 32)
                else: d.ellipse(R(x, y, x + 23, y + 23), fill=c, outline=INK, width=2 * Q)


# Gross 2027 estimates, € million: Expenditure Report 2027 part 3, table 1, and the Social Protection programme table.
SPEND = {"Health": 29_110, "Other welfare payments": 30_966 - 13_038, "Schools": 14_435, "Pensions": 13_038, "Housing and water": 9_427 + 2_347, "Children and disability": 7_585,
         "Justice and Gardaí": 2_758 + 686 + 228 + 2_146 + 87 + 69 + 29, "Transport": 5_551, "College and training": 4_056 + 1_286}


def diary():
    v = pd.Series(SPEND).sort_values(ascending=False); v["Everything else"] = 123_834 - v.sum(); f = v / v.sum() * minutes(50_000)
    n = np.floor(f).astype(int); n[(n - f).sort_values().index[:minutes(50_000) - n.sum()]] += 1; return n


@card(["Where the tax", "morning goes"], lambda s: (lambda n: [f"On €50,000, tax takes {minutes(50_000)} minutes of your day. Split like the budget,", f"{n['Health']} go to health, {n['Pensions']} to pensions and {n['Schools']} to schools."])(diary()),
      ["Your tax isn’t earmarked: this assumes it is spent like the whole 2027 budget, which VAT and company tax", "also fund. Interest on the national debt is left out. Pensions are welfare pensions; retired public servants", "are under their own departments. Dept of Public Expenditure, Budget 2027; KPMG 2027 tax rates."], 1350)
def tax_diary(s, d, T):
    n = diary(); print(n, n.sum()); y0, t, per = 345, 0, 8.1; x0, x1 = 170, 1015
    for i, (l, m) in enumerate(n.items()):
        y, h = y0 + t * per, m * per; hot = l in ("Health", "Pensions", "Schools"); c = SUN if hot else SAND
        d.rounded_rectangle(R(x0, y + 2, x1, y + h - 2), 7 * Q, fill=c)
        T(x0 + 20, y + h / 2, l, 34 if hot else 26, 700 if hot else 500, an="lm"); T(x1 - 20, y + h / 2, f"{m} min", 34 if hot else 26, 700 if hot else 500, an="rm")
        T(x0 - 18, y + 3, clock(t), 25, 700 if not t else 500, an="ra"); t += m
    d.line(R(x0, y0 + t * per + 4, x1, y0 + t * per + 4), fill=INK, width=4 * Q); T(x0 - 18, y0 + t * per + 4, clock(t), 25, 700, an="rm"); T(x0 + 20, y0 + t * per + 14, "Now you’re working for yourself", 28, 700)


def people(lo, hi, year=2026):
    a = pd.read_csv(DATA / "cso_population_by_age_pea11.csv"); return a[(a.year == year) & a.age.between(lo, hi)].people.sum()


# 2026 estimates, € million. Schools leave out the pensions of retired staff.
STATE_PENSION, CHILDCARE, CHILD_BENEFIT, SCHOOLS = 8_652.155 + 1_327.579, 1_480, 2_213.654, 14_101.252 - 1_563.879


def heads():
    return STATE_PENSION * 1e6 / people(66, 99), CHILDCARE * 1e6 / people(0, 14)


@card(["€12,000 for the old,", "€1,500 for childcare"], lambda s: (lambda a, b: [f"That is State pension per person aged 66 or over, and childcare", f"funding per child under 15. One is {a / b:.0f} times the other."])(*heads()),
      ["One coin is €500 a year. Total 2026 budget divided by everyone that age, whether or not they get it.", "People paid in for many of these pensions. Parents also get child benefit, which isn’t counted here.", "Department of Public Expenditure, Budget 2026; CSO population, April 2026, table PEA11."])
def old_and_young(s, d, T):
    a, b = heads(); print(a, b, a / b); base = 860; assert round(a, -3) == 12_000 and round(b, -2) == 1_500, "the title is hard-coded"
    for x, v, h, l in ((120, a, 230, "Each person 66 or over"), (610, b, 130, "Each child under 15")):
        person(d, x + 60, base, h); top = coins(d, x + 140, base, 150, round(v / 500), 16.5); T(x + 215, top - 14, f"€{round(v, -2):,.0f}", 46, 700, an="ms"); T(x + 130, base + 14, l, 27, 700, an="ma")
    ground(d, base)


def child():
    n = people(0, 17); return [v * 1e6 / n for v in (SCHOOLS, CHILD_BENEFIT, CHILDCARE)]


@card(["Add in school and", "the young catch up"], lambda s: [f"Count schools and child benefit as well as childcare, and each child", f"gets about €{round(sum(child()), -2):,.0f} a year. The State pension is €{round(heads()[0], -2):,.0f}."],
      ["One coin is €500 a year, averaged over everyone aged 66 or over, or under 18. Health is left out on both sides;", "it would add more for older people. Schools include buildings, not retired teachers’ pensions. Figures rounded.", "Department of Public Expenditure, Budget 2026; CSO population, April 2026, table PEA11."])
def catch_up(s, d, T):
    a, c = heads()[0], child(); print(a, c, sum(c)); base, t = 860, 15
    person(d, 150, base, 215); top = coins(d, 235, base, 150, round(a / 500), t); T(310, top - 14, f"€{round(a, -2):,.0f}", 42, 700, an="ms"); T(250, base + 14, "Each person 66 or over", 27, 700, an="ma")
    person(d, 590, base, 130); y = base; n = to_parts(c); coins(d, 650, base, 150, sum(n), t); top = base - 39 - sum(n) * t; T(725, top - 14, f"€{round(sum(c), -2):,.0f}", 42, 700, an="ms"); T(730, base + 14, "Each child under 18", 27, 700, an="ma")
    at = base - 19.5
    for m, v, l in zip(n, c, ("School", "Child benefit", "Childcare")):
        d.line(R(812, at - 3, 824, at - 3, 824, at - m * t + 3, 812, at - m * t + 3), fill=INK, width=3 * Q); T(836, at - m * t / 2, f"{l} €{round(v, -2):,.0f}", 23, 700, an="lm"); at -= m * t
    ground(d, base)


def to_parts(c, unit=500):
    """Coins per part, rounded so that they add to the rounded total."""
    v = np.array(c) / unit; n = np.floor(v).astype(int); n[np.argsort(n - v)[:round(v.sum()) - n.sum()]] += 1; return n


def support(year):
    return people(20, 65, year) / people(66, 99, year)


@card(["Six to one", "is now four to one"], [f"In 2009, Ireland had {support(2009):.0f} people of working age for each person of", f"pension age. In 2026, it has {support(2026):.0f}."],
      ["Working age is 20 to 65; pension age is 66 and over. Not everyone of working age has a job, and some", "people over 66 do. CSO population estimates, table PEA11."])
def six_to_four(s, d, T):
    base = 860; print({y: round(support(y), 2) for y in range(1996, 2027)})
    for x, y in ((63, 2009), (640, 2026)):
        n = round(support(y)); w = 72
        for i in range(n): person(d, x + 36 + i * w, base, 150)
        x1 = x + n * w; d.rounded_rectangle(R(x - 2, base - 178, x1 + 2, base - 162), 6 * Q, fill=INK); person(d, (x + x1) / 2, base - 182, 200, GARNET); T((x + x1) / 2, base + 16, str(y), 40, 800, True, an="ma")
    ground(d, base)


@card(["The house earned", "more than you did"], lambda s: (lambda m: [f"In 2000, the average home rose by €{round(m.housePrice[2000] - m.housePrice[1999], -2):,.0f}.", f"The average worker was paid €{round(m.annualWage[2000], -2):,.0f} for the whole year."])(mortgage()),
      ["The shaded bar is the average gross wage. The house is how much the average price rose that year; it is", "red where the house won. 2004 was a dead heat. Not adjusted for inflation. CSO, author’s series."])
def house_earned(s, d, T):
    m = mortgage(); q = pd.DataFrame(dict(rise=m.housePrice.diff(), wage=m.annualWage)).loc[1995:2007]; print(q.assign(r=q.rise / q.wage)); base = 870
    for i, (y, r) in enumerate(q.iterrows()):
        x, h, w, won = 66 + i * 74, r.rise / 34_000 * 470, r.wage / 34_000 * 470, r.rise > r.wage * 1.01
        d.rectangle(R(x - 3, base - w, x + 61, base), fill=SAND); house(d, x + 8, base, 42, h, GARNET if won else INK, PAPER, detail=False); d.rectangle(R(x - 3, base - w - 2, x + 61, base - w + 2), fill=PAPER if won else INK)
        T(x + 29, base + 12, f"’{y % 100:02d}", 25, 700 if won else 500, an="ma")
    ground(d, base)


def terms():
    m = mortgage().loc[2024]; loan = m.initialMonthlyPayment * annuity(m.initialRatePct, 300); return loan, {y: (loan / annuity(m.initialRatePct, y * 12), loan / annuity(m.initialRatePct, y * 12) * y * 12 - loan) for y in (25, 35)}


@card(["€280 a month less,", "€97,000 more"], lambda s: (lambda t: ["Stretch a mortgage on the average 2024 home from 25 years to 35", f"and each payment drops €{t[25][0] - t[35][0]:.0f}. The interest bill grows by {k(t[35][1] - t[25][1])}."])(terms()[1]),
      ["One coin is €10,000 of interest. A €334,000 loan (price less one year’s pay) at 2024’s 4.2%, held to the end.", "Not adjusted for inflation, which makes later payments easier to bear. Central Bank of Ireland, author’s model."])
def ten_more_years(s, d, T):
    loan, t = terms(); print(loan, t); base = 830; assert round(t[25][0] - t[35][0], -1) == 280 and round(t[35][1] - t[25][1], -3) == 97_000, "the title is hard-coded"
    for x, y in ((110, 25), (610, 35)):
        p, i = t[y]; top = coins(d, x, base, 170, round(i / 1e4), 13); T(x + 85, top - 14, k(i), 50, 700, an="ms"); T(x + 190, base - 62, "of interest", 27, 500)
        T(x, base + 14, f"{y} years", 40, 800, True); T(x, base + 66, f"€{p:,.0f} a month", 30, 700)
    ground(d, base)


if __name__ == "__main__":
    for n in sys.argv[1:] or [c for c in CARDS if c not in BEFORE]: CARDS[n](None)
