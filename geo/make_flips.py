"""Private curiosity list: homes resold within five years for much more. Writes to private/ (git-ignored)."""

from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .properties import load

OUT = Path(__file__).parent.parent / "private"


def pairs(d: pd.DataFrame) -> pd.DataFrame:
    d = d[(d["Not Full Market Price"] == "No") & ~d.is_multi].sort_values(["pid", "date_of_sale"])
    g = d.groupby("pid")
    p = pd.DataFrame({
        "address": d.Address, "county": d.County, "eircode": d.ec_final,
        "bought": g.date_of_sale.shift(), "sold": d.date_of_sale,
        "paid": g.paid.shift(), "got": d.paid,
        "was_new": g["Description of Property"].shift().fillna("").str.startswith("New"),
        "now_new": d["Description of Property"].fillna("").str.startswith("New"),
        "vat_ex": g["VAT Exclusive"].shift() == "Yes",
        "address_then": g.Address.shift(),
    }).dropna(subset=["bought"])
    p["years"] = (p.sold - p.bought).dt.days / 365.25
    p["gain"] = p.got - p.paid
    p["x"] = p.got / p.paid
    p["per_day"] = p.gain / (p.years * 365.25)
    return p


def main():
    p = pairs(load())
    q = p[p.years.between(0.25, 5) & ~p.now_new & (p.paid >= 40_000) & (p.gain > 0)].copy()
    nums = lambda s: set(re.findall(r"\d+", s.split(" DUBLIN ")[0]))
    same_no = [not nums(a) or not nums(b) or bool(nums(a) & nums(b)) for a, b in zip(q.address, q.address_then)]
    q = q[same_no]
    # The register has block sales filed under one flat, typos and part-shares. Set those apart.
    flat = q.address.str.contains(r"\b(?:APT|APARTMENT|FLAT|UNIT)\b", case=False)
    block = q.address.str.contains(r"OTHERS|\bETC\b|CONVENT|MONASTERY|CLINIC|NURSING|HOTEL|SCHOOL|\bLAND", case=False) | \
        q.address_then.str.contains(r"OTHERS|\bETC\b", case=False) | (flat & (q.got > 1_500_000) & (q.x > 1.5))
    q["doubt"] = np.where(block, "Probably a whole block or institution", np.where(q.x > 4, "Probably a typo, part-share or rebuild",
                          np.where(q.x > 2.2, "Likely renovated, extended or rebuilt", "")))
    q["odd"] = block | (q.x > 4)
    OUT.mkdir(exist_ok=True)
    q.sort_values("gain", ascending=False).drop(columns=["now_new"]).to_csv(OUT / "flips.csv", index=False)
    clean = q[~q.odd]
    tabs = {
        "Biggest gain": clean.sort_values("gain", ascending=False),
        "Fastest money": clean[clean.years <= 1.5].sort_values("per_day", ascending=False),
        "Biggest losses": p[p.years.between(0.25, 5) & (p.paid >= 40_000) & p.x.between(0.25, 1)].assign(doubt="").sort_values("gain"),
        "Too odd to believe": q[q.odd].sort_values("gain", ascending=False),
    }
    eur = lambda v: f"{'-' if v < 0 else ''}€{abs(v):,.0f}"
    body = ""
    for i, (name, t) in enumerate(tabs.items()):
        rows = "".join(
            f"<tr><td><a target=_blank rel=noreferrer href='https://www.openstreetmap.org/search?query={html.escape((r.eircode or r.address).replace(chr(39), ''), quote=True)}'>"
            f"{html.escape(r.address.title())}</a><small>{r.county}{' ' + r.eircode if r.eircode else ''}{'<br>' + r.doubt if r.doubt else ''}</small></td>"
            f"<td>{r.bought:%b %Y}<small>{eur(r.paid)}</small></td><td>{r.sold:%b %Y}<small>{eur(r.got)}</small></td>"
            f"<td class=g>{eur(r.gain)}<small>{r.x:.1f}x in {r.years:.1f} yrs</small></td></tr>"
            for r in t.head(100).itertuples())
        body += f"<section id=s{i} {'hidden' if i else ''}><table><tr><th>Home<th>Bought<th>Sold<th>Difference</tr>{rows}</table></section>"
    btn = "".join(f"<button data-i={i} aria-pressed={'true' if not i else 'false'}>{n}</button>" for i, n in enumerate(tabs))
    med = q.groupby("county").agg(resales=("x", "size"), typical=("x", "median")).query("resales>=100")
    (OUT / "flips.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Flips (private)</title><link rel=stylesheet href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;700&family=Instrument+Sans:wght@400;600&display=swap">
<style>body{{margin:0;background:#E8EBE9;color:#1B2A30;font:16px/1.4 'Instrument Sans',sans-serif}}main{{max-width:900px;margin:auto;padding:32px 16px}}
h1{{font:700 44px/1 'Bricolage Grotesque',sans-serif;margin:0 0 12px}}p{{max-width:62ch}}button{{font:600 15px 'Instrument Sans';padding:9px 14px;margin:0 6px 8px 0;border:1px solid #9AA8A8;background:none;color:inherit;border-radius:99px;cursor:pointer}}
button[aria-pressed=true]{{background:#1B2A30;color:#fff}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th{{text-align:left;font-weight:600;padding:8px}}td{{padding:10px 8px;border-top:1px solid #C6CECC;vertical-align:top}}
small{{display:block;color:#53656A}}a{{color:inherit}}.g{{font-weight:600;white-space:nowrap}}</style>
<main><h1>Bought, then sold for more</h1><p>{len(q):,} second-hand homes resold at a profit within five years. The register doesn't show extensions, renovations or part-shares, so treat big jumps as a question. Private file: it names individual homes.</p>
<nav>{btn}</nav>{body}</main><script>document.querySelector('nav').onclick=e=>{{const b=e.target.closest('button');if(!b)return;document.querySelectorAll('nav button').forEach(x=>x.setAttribute('aria-pressed',x===b));document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!=b.dataset.i)}}</script></html>""", encoding="utf-8")
    print(f"{len(p):,} resales; {len(q):,} profitable within 5 yrs")
    for n, t in tabs.items():
        print("\n##", n); print(t.head(8)[["address", "address_then", "county", "bought", "sold", "paid", "got", "x"]].to_string())
    allq = p[p.years.between(0.25, 5) & ~p.now_new & (p.paid >= 40_000) & p.x.between(0.25, 4)]
    print("typical 5yr resale x", allq.x.median(), len(allq))


if __name__ == "__main__":
    main()
