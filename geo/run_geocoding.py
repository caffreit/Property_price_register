"""Run the local hybrid waterfall geocoder on a PPR slice and print a detailed coverage report."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import pandas as pd

from .ecaf_index import DEFAULT_CACHE_DIR, DEFAULT_EIRCODES_CSV, build_ecaf_index
from .osm_index import DEFAULT_OUT_DIR, DEFAULT_PBF, build_osm_index
from .geocoder import HybridLocalGeocoder

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_PPR_PARQUET = PROJECT_ROOT / "dashboard" / "data" / "ppr_processed.parquet"


def main():
    parser = argparse.ArgumentParser(description="Run hybrid local geocoder on PPR data")
    parser.add_argument("--county", type=str, default="Dublin", help="Filter by county (or 'ALL')")
    parser.add_argument("--min-year", type=int, default=2024, help="Minimum year to include")
    parser.add_argument("--max-year", type=int, default=None, help="Maximum year to include (inclusive)")
    parser.add_argument("--ppr", type=Path, default=DEFAULT_PPR_PARQUET)
    parser.add_argument("--ecaf", type=Path, default=DEFAULT_CACHE_DIR / "ecaf_dublin.parquet")
    parser.add_argument("--osm-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_CACHE_DIR / "dublin_2024_2025_geocoded.parquet")
    parser.add_argument("--rebuild-indices", action="store_true")
    args = parser.parse_args()

    t0 = time.time()

    if args.rebuild_indices or not args.ecaf.exists():
        build_ecaf_index(csv_path=DEFAULT_EIRCODES_CSV, output_path=args.ecaf, dublin_only=(args.county.upper() == "DUBLIN"))
    if args.rebuild_indices or not (args.osm_dir / "streets.parquet").exists():
        build_osm_index(pbf_path=DEFAULT_PBF, out_dir=args.osm_dir, dublin_only=(args.county.upper() == "DUBLIN"))

    print(f"\nLoading PPR data from {args.ppr}...")
    df = pd.read_parquet(args.ppr)
    if args.county.upper() != "ALL":
        df = df[df["County"].str.lower() == args.county.lower()]
    if args.min_year:
        df = df[df["year"] >= args.min_year]
    if args.max_year:
        df = df[df["year"] <= args.max_year]
    df = df.reset_index(drop=True)
    print(f"Selected {len(df):,} rows (county={args.county}, years={args.min_year}..{args.max_year or 'max'})")

    geocoder = HybridLocalGeocoder(ecaf_parquet=args.ecaf, osm_dir=args.osm_dir)
    t1 = time.time()
    geocoded = geocoder.geocode_dataframe(df)
    elapsed = time.time() - t1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    geocoded.to_parquet(args.out, index=False)

    print("\n" + "=" * 70)
    print(f"GEOCODING COVERAGE REPORT ({len(geocoded):,} rows in {elapsed:.1f}s)")
    print("=" * 70)

    order = [
        "rooftop_eircode",
        "rooftop_address",
        "street_interpolated",
        "rooftop_building",
        "street_exact",
        "estate_or_place",
        "street_fuzzy",
        "locality_centroid",
        "routing_key_centroid",
        "unmatched",
    ]
    counts = geocoded["geo_precision"].value_counts()
    cum = 0
    for tier in order:
        n = int(counts.get(tier, 0))
        pct = n / len(geocoded) * 100
        cum += n if tier != "unmatched" else 0
        cum_pct = cum / len(geocoded) * 100
        marker = f"(cum {cum_pct:5.1f}%)" if tier != "unmatched" else ""
        print(f"  {tier:<22} {n:>7,}  ({pct:5.1f}%)  {marker}")

    street_or_better = geocoded["geo_precision"].isin([
        "rooftop_eircode", "rooftop_address", "street_interpolated",
        "rooftop_building", "street_exact", "estate_or_place", "street_fuzzy",
    ]).sum()
    rooftop_like = geocoded["geo_precision"].isin([
        "rooftop_eircode", "rooftop_address", "street_interpolated", "rooftop_building",
    ]).sum()

    print("-" * 70)
    print(f"  ECAF enriched:         {geocoded['ecaf_matched'].sum():>7,}  ({geocoded['ecaf_matched'].mean()*100:5.1f}%)")
    print(f"  Rooftop / near-roof:   {rooftop_like:>7,}  ({rooftop_like/len(geocoded)*100:5.1f}%)")
    print(f"  Street/Estate or bet.: {street_or_better:>7,}  ({street_or_better/len(geocoded)*100:5.1f}%)")
    print(f"  Saved to: {args.out}")
    print(f"  Total runtime: {time.time() - t0:.1f}s")

    # Show sample lower-precision / unmatched rows for inspection
    for label in ["unmatched", "routing_key_centroid", "locality_centroid"]:
        sub = geocoded[geocoded["geo_precision"] == label]
        if not sub.empty:
            print(f"\nSample '{label}' rows ({len(sub):,} total):")
            for r in sub[["Address", "Eircode", "Description of Property", "canonical_address"]].head(8).itertuples(index=False):
                print(f"  - {r.Address} | EC={r.Eircode} | {r._2} | ECAF={r.canonical_address}")


if __name__ == "__main__":
    main()
