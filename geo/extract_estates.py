"""Extract a Pareto-ranked list of repeated estates/developments for high-ROI geocoding.

Why:
  Instead of paying to geocode 50,000+ individual addresses, grouping unmatched & coarse
  sales by normalized (Estate / Development, Locality, County) yields a compact list where
  1 API lookup places 10–210 houses at once.

Outputs:
  1) geo_cache/estates_missing_or_coarse.csv
     Ranked estates currently in (unmatched, routing_key_centroid, locality_centroid, townland_centroid)
     that have >= --min-sales sales, with clean API-ready query strings & sample Eircodes.
  2) geo_cache/estates_already_located_stacked.csv
     Ranked estates already placed at street/estate level (like Marina Village, Malahide)
     where many houses share one midpoint coordinate (for reference or optional sub-estate work).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .normalize import normalize_text, parse_ppr_address

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "geo_cache" / "ppr_all_geocoded.parquet"
OUT_DIR = PROJECT_ROOT / "geo_cache"

_HOUSE_PREFIX_RE = re.compile(
    r"^(?:APT\.?|APARTMENT|FLAT|UNIT|NO\.?|NUMBER|HOUSE|HSE\.?|SITE|LOT|PLOT|BLK\.?|BLOCK)\s*[A-Z0-9/-]*[\s,.-]*",
    re.IGNORECASE,
)
_LEADING_NUM_RE = re.compile(r"^\d+[A-Z]?(?:\s*[-/]\s*\d+[A-Z]?)?\s+", re.IGNORECASE)
_DOUBLE_SPACE_RE = re.compile(r"\s+")


def clean_estate_query(address: str, county: str, canonical: str = "") -> tuple[str, str]:
    """
    Build a normalized grouping key AND a clean human/API-ready query string for an estate/street
    by stripping apartment/house numbers while preserving estate name, road, locality, and county.
    """
    raw = str(address or "").strip()
    c_str = str(county or "").strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]

    cleaned_parts: list[str] = []
    for idx, p in enumerate(parts):
        # Strip Land Registry folio tags
        p = re.sub(r"\b[A-Z]{2}\d{4,}\w*\b|\(PART OF\)", " ", p, flags=re.IGNORECASE).strip()
        if idx == 0:
            # Strip leading Apt/Unit/No/House number from first segment
            prev = None
            while prev != p:
                prev = p
                p = _HOUSE_PREFIX_RE.sub("", p).strip(" ,.-")
                p = _LEADING_NUM_RE.sub("", p).strip(" ,.-")
        elif idx == 1:
            # Also strip "Block A" / "Block 6" if it's a bare block label
            if re.fullmatch(r"(?:BLOCK|BLK|PHASE|FLOOR|LEVEL)\s*[A-Z0-9-]+", p, re.IGNORECASE):
                continue
        p = _DOUBLE_SPACE_RE.sub(" ", p).strip()
        if not p:
            continue
        norm_p = normalize_text(p)
        if norm_p in {"IRELAND", "EIRE", f"CO {c_str.upper()}", f"COUNTY {c_str.upper()}", c_str.upper()}:
            continue
        cleaned_parts.append(p)

    # Deduplicate adjacent identical segments
    dedup_parts: list[str] = []
    seen = set()
    for p in cleaned_parts:
        np_ = normalize_text(p)
        if np_ and np_ not in seen:
            seen.add(np_)
            dedup_parts.append(p)

    # Fallback to parsed street/locality if everything got stripped
    if not dedup_parts:
        parsed = parse_ppr_address(raw, county=c_str)
        dedup_parts = (parsed["street_candidates"][:1] + parsed["locality_candidates"][:1]) or [raw]

    key_core = ", ".join(normalize_text(p) for p in dedup_parts[:2])
    estate_key = f"{key_core} | {c_str.upper()}"

    # Clean Title-case API query string
    query_parts = [p.title() if p.isupper() else p for p in dedup_parts[:3]]
    if c_str and c_str.lower() not in " ".join(query_parts).lower():
        query_parts.append(f"Co. {c_str}" if c_str.lower() != "dublin" else "Dublin")
    query_parts.append("Ireland")
    query = ", ".join(query_parts)
    return estate_key, query


def extract_estates(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path = OUT_DIR,
    min_sales: int = 5,
    include_townlands: bool = False,
):
    df = pd.read_parquet(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Missing or coarse-only rows (highest ROI: 1 lookup places whole estate accurately!)
    target_tiers = ["unmatched", "routing_key_centroid", "locality_centroid"]
    if include_townlands:
        target_tiers.append("townland_centroid")

    sub = df[df["geo_precision"].isin(target_tiers)].copy()
    keys_and_queries = [
        clean_estate_query(a, c, cn)
        for a, c, cn in zip(sub["Address"], sub["County"], sub["canonical_address"])
    ]
    sub["estate_key"] = [kq[0] for kq in keys_and_queries]
    sub["api_query"] = [kq[1] for kq in keys_and_queries]

    # Pick the most common clean query & best sample Eircode per estate_key
    def _first_nonempty(s):
        for x in s:
            if isinstance(x, str) and x.strip():
                return x.strip()
        return ""

    agg = (
        sub.groupby("estate_key", sort=False)
        .agg(
            total_sales=("Price", "size"),
            unmatched_sales=("geo_precision", lambda s: int((s == "unmatched").sum())),
            recent_2022_25=("year", lambda s: int((s >= 2022).sum())),
            county=("County", "first"),
            api_query=("api_query", lambda s: s.value_counts().index[0]),
            sample_eircode=("Eircode", _first_nonempty),
            sample_address=("Address", "first"),
            current_precision=("geo_precision", lambda s: s.value_counts().index[0]),
        )
        .reset_index()
        .sort_values(["total_sales", "unmatched_sales"], ascending=False)
        .reset_index(drop=True)
    )

    agg["cum_sales"] = agg["total_sales"].cumsum()
    agg["cum_pct_of_pool"] = (agg["cum_sales"] / len(sub) * 100.0).round(2)

    filtered = agg[agg["total_sales"] >= min_sales].copy()
    out_missing = out_dir / "estates_missing_or_coarse.csv"
    filtered.to_csv(out_missing, index=False)

    print("=" * 78)
    print(f"MISSING / COARSE ESTATES QUEUE (pool = {len(sub):,} sales across {len(agg):,} unique estates)")
    print("=" * 78)
    for k in [50, 100, 250, 500, 1000, 2500, 5000]:
        if k <= len(agg):
            cov = int(agg["total_sales"].head(k).sum())
            min_n = int(agg["total_sales"].iloc[k - 1])
            avg_roi = cov / k
            print(
                f"  Top {k:>5,} estates -> {cov:>6,} sales ({cov/len(sub)*100:5.1f}% of pool) "
                f"| avg {avg_roi:4.1f} sales/call | min {min_n} sales"
            )
    print(f"\nSaved {len(filtered):,} estates (with >= {min_sales} sales, covering {filtered['total_sales'].sum():,} rows) -> {out_missing}")

    # 2) Already-located stacked estates (like Marina Village) for visibility
    stacked = df[df["geo_precision"].isin(["street_exact", "estate_or_place", "rooftop_building"])].copy()
    st_agg = (
        stacked.groupby(["County", "matched_label", "geo_precision", "lat", "lng"], sort=False)
        .agg(
            total_sales=("Price", "size"),
            recent_2024_25=("year", lambda s: int((s >= 2024).sum())),
            unique_addresses=("Address", "nunique"),
            sample_address=("Address", "first"),
        )
        .reset_index()
        .sort_values("total_sales", ascending=False)
    )
    out_stacked = out_dir / "estates_already_located_stacked.csv"
    st_agg[st_agg["total_sales"] >= 20].to_csv(out_stacked, index=False)
    print(f"Saved {len(st_agg[st_agg['total_sales'] >= 20]):,} already-located stacked estates (>=20 sales) -> {out_stacked}")

    print("\nTop 25 Missing/Coarse Estates (ready for API lookup):")
    print(
        filtered[["total_sales", "unmatched_sales", "recent_2022_25", "county", "sample_eircode", "api_query"]]
        .head(25)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Pareto-ranked estate list for low-cost API geocoding")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--min-sales", type=int, default=5)
    parser.add_argument("--include-townlands", action="store_true")
    args = parser.parse_args()
    extract_estates(
        input_path=args.input,
        out_dir=args.out_dir,
        min_sales=args.min_sales,
        include_townlands=args.include_townlands,
    )
