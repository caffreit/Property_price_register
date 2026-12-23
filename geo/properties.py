"""Give every home one ID, so several sales of the same home become one home with a history.

Two sales are the same home if they share an Eircode, or share a cleaned-up address that points
to one specific home (a house/flat number, or a name like "Rose Cottage"). Area-only addresses
such as "Cartron, Kinvara" could be anyone's, so without an Eircode they are never merged.
"""

from __future__ import annotations

import re

import pandas as pd

from .normalize import normalize_eircode, normalize_street
from .refine import CACHE, OUT, squash

_TAIL = re.compile(r"\b(?:CO|COUNTY) [A-Z]+$|\bIRELAND$|\bDUBLIN (?:\d{1,2}W?)$|\bDUBLIN$")
_MULTI = re.compile(r"^\D{0,12}\d+[A-Z]?\s*(?:-|TO|&|AND|,)\s*\d+|\b(?:APTS|APARTMENTS|UNITS|NOS|SITES?|LANDS?|HOUSES) \d", re.I)
_NUMBERED = re.compile(r"^(?:(?:APT|APARTMENT|FLAT|UNIT|NO|NUMBER|HOUSE|SITE)\.? *)?[A-Z]?\d+[A-Z]?\b", re.I)


_NAMED = re.compile(r"\b(?:HOUSE|COTTAGE|LODGE|VILLA|BUNGALOW|FARMHOUSE|RECTORY|MANOR HOUSE|GATE LODGE|MEWS HOUSE)$")


def add_property_id(d: pd.DataFrame) -> pd.DataFrame:
    a = d.Address.fillna("")
    county = d.County.fillna("")
    norm = a.map(normalize_street)
    for _ in range(3):
        norm = norm.str.replace(_TAIL, "", regex=True).str.strip()
    norm = pd.Series([n[: -len(c)].strip() if n.endswith(" " + c) else n for n, c in zip(norm, county.str.upper())], index=d.index)
    norm = norm.str.replace(r"^(?:NUMBER|NO|HOUSE) (?=\d)", "", regex=True).str.replace(r"^(?:APT|FLAT|UNIT) (?=\w)", "APARTMENT ", regex=True)
    areas = pd.read_parquet(CACHE / "osm_ireland/places.parquet", columns=["name_norm", "street_norm"])
    areas = set(areas.street_norm.map(squash)) | set(pd.read_parquet(CACHE / "osm_ireland/streets.parquet", columns=["street_norm"]).street_norm.map(squash))
    first = a.str.split(",").str[0].map(normalize_street)
    has_more = a.str.contains(",", regex=False)
    multi = a.str.contains(_MULTI)
    specific = ~multi & (first.str.match(_NUMBERED) | (has_more & first.str.contains(_NAMED) & (first.str.len() >= 9) & ~first.map(squash).isin(areas)))
    ec = d.Eircode.map(normalize_eircode)
    akey = norm.map(squash) + "|" + county

    # An address seen with exactly one Eircode takes that Eircode for its other sales too.
    k = pd.DataFrame({"k": akey, "ec": ec})[specific & (ec != "")].drop_duplicates()
    one = k.groupby("k").ec.agg(["first", "size"])
    ec2 = ec.where(ec != "", akey.where(specific).map(one.loc[one["size"] == 1, "first"]).fillna(""))
    key = ec2.where(ec2 != "", akey.where(specific, "row:" + pd.Series(range(len(d)), index=d.index).astype(str)))
    d = d.copy()
    d["pid"] = pd.factorize(key)[0]
    # New-build prices are filed without VAT; buyers paid 13.5% on top.
    d["paid"] = d.Price.where(d["VAT Exclusive"] != "Yes", d.Price * 1.135)
    d["ec_final"], d["is_multi"], d["specific"] = ec2, multi, specific
    # The register sometimes lists one sale twice (same home, price and date within a fortnight).
    s = d.sort_values(["pid", "date_of_sale"])
    dup = s.pid.eq(s.pid.shift()) & s.Price.eq(s.Price.shift()) & ((s.date_of_sale - s.date_of_sale.shift()).dt.days <= 14)
    return d.loc[~d.index.isin(s.index[dup])]


def load() -> pd.DataFrame:
    return add_property_id(pd.read_parquet(OUT))


if __name__ == "__main__":
    raw = pd.read_parquet(OUT)
    d = add_property_id(raw)
    n = d.groupby("pid").size()
    print(f"{len(raw):,} sales -> {len(d):,} after removing {len(raw)-len(d):,} double entries -> {len(n):,} homes")
    print("times sold:", n.value_counts().sort_index().head(8).to_dict())
    old = raw.groupby([raw.Address.fillna("").str.strip().str.upper(), "County"]).ngroups
    print("homes if grouped by exact address text:", f"{old:,}")
    print("sold twice+ in one calendar year:", int((d.groupby(["pid", "year"]).size() > 1).sum()))
    ex = n[n >= 5].index[:3]
    print(d[d.pid.isin(ex)].sort_values(["pid", "date_of_sale"])[["pid", "date_of_sale", "Address", "County", "Eircode", "Price"]].to_string())
