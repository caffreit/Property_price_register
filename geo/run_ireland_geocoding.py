"""Geocode the entire Irish Property Price Register (2010-2025, all 26 counties) county-by-county."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import pandas as pd

from .geocoder import HybridLocalGeocoder

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_PPR = PROJECT_ROOT / "dashboard" / "data" / "ppr_processed.parquet"
DEFAULT_ECAF = PROJECT_ROOT / "geo_cache" / "ecaf_ppr.parquet"
DEFAULT_OSM_DIR = PROJECT_ROOT / "geo_cache" / "osm_ireland"
DEFAULT_OUT = PROJECT_ROOT / "geo_cache" / "ppr_all_geocoded.parquet"
DASHBOARD_MARKERS = PROJECT_ROOT / "dashboard" / "data" / "map_markers.json"


def export_dashboard_markers(geocoded: pd.DataFrame, year: int = 2025, out_path: Path = DASHBOARD_MARKERS):
    """Export real geocoded markers for the FastAPI dashboard (replacing county-centroid fallbacks)."""
    sub = geocoded[(geocoded["year"] == year) & geocoded["lat"].notna() & geocoded["lng"].notna()].copy()
    markers = [
        {
            "lat": round(float(lat), 5),
            "lng": round(float(lng), 5),
            "price": float(price),
            "address": str(addr),
            "county": str(county),
            "date": dt,
            "property_type": str(ptype),
            "size": str(sz) if sz else "",
            "eircode": str(ec) if ec else "",
            "source": str(prec),
            "matched_label": str(ml) if ml else "",
        }
        for lat, lng, price, addr, county, dt, ptype, sz, ec, prec, ml in zip(
            sub["lat"],
            sub["lng"],
            sub["Price"],
            sub["Address"].fillna(""),
            sub["County"].fillna(""),
            sub["date_of_sale"].dt.strftime("%Y-%m-%d"),
            sub["Description of Property"].fillna("Unknown"),
            sub["Property Size Description"].fillna(""),
            sub["Eircode"].fillna(""),
            sub["geo_precision"].fillna(""),
            sub["matched_label"].fillna(""),
        )
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(markers, f)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {len(markers):,} real geocoded {year} dashboard markers -> {out_path} ({size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Geocode all-Ireland PPR dataset county-by-county")
    parser.add_argument("--ppr", type=Path, default=DEFAULT_PPR)
    parser.add_argument("--ecaf", type=Path, default=DEFAULT_ECAF)
    parser.add_argument("--osm-dir", type=Path, default=DEFAULT_OSM_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--export-dashboard", action="store_true", help="Also write real 2025 markers to dashboard/data/map_markers.json")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading PPR data from {args.ppr}...")
    ppr = pd.read_parquet(args.ppr)
    print(f"Loaded {len(ppr):,} sales across {ppr['County'].nunique()} counties ({ppr['year'].min()}–{ppr['year'].max()})")

    print(f"Loading PPR-filtered ECAF index from {args.ecaf}...")
    ecaf_all = pd.read_parquet(
        args.ecaf,
        columns=[
            "eircode_norm", "routing_key", "house_num_norm", "street_norm",
            "street2_norm", "group_norm", "building_norm",
            "loc1_norm", "loc2_norm", "loc3_norm",
            "BUILDING_NUMBER", "BUILDING_GROUP_NAME", "PRIMARY_THOROUGHFARE", "PRIMARY_LOCALITY",
        ],
    )
    print(f"Loaded {len(ecaf_all):,} ECAF records")

    print(f"Loading All-Ireland OSM tables from {args.osm_dir}...")
    addr_all = pd.read_parquet(args.osm_dir / "addresses.parquet")
    st_all = pd.read_parquet(args.osm_dir / "streets.parquet")
    pl_all = pd.read_parquet(args.osm_dir / "places.parquet")
    rk_all = pd.read_parquet(args.osm_dir / "routing_keys.parquet")

    # Pre-group OSM tables by county for fast low-memory per-county loading
    addr_by_c = dict(tuple(addr_all.groupby("county", sort=False)))
    st_by_c = dict(tuple(st_all.groupby("county", sort=False)))
    pl_by_c = dict(tuple(pl_all.groupby("county", sort=False)))
    del addr_all, st_all, pl_all
    gc.collect()

    counties = sorted(ppr["County"].dropna().unique().tolist())
    county_results: list[pd.DataFrame] = []
    county_summary_rows = []

    print("\nGeocoding county-by-county:")
    print(f"{'County':<13} {'Sales':>8} {'Unique':>8} {'Matched':>8} {'Fine/TL':>8} {'Time':>6}")
    print("-" * 58)

    empty_addr = pd.DataFrame(columns=["eircode_norm", "routing_key", "house_num_norm", "street_norm", "housename_norm", "suburb_norm", "lat", "lng"])
    empty_st = pd.DataFrame(columns=["street_norm", "lat", "lng", "seg_count"])
    empty_pl = pd.DataFrame(columns=["name_norm", "street_norm", "kind", "lat", "lng"])

    fine_tiers = {
        "rooftop_eircode", "rooftop_address", "street_interpolated",
        "rooftop_building", "street_exact", "estate_or_place",
        "street_fuzzy", "townland_centroid",
    }

    for county in counties:
        tc = time.time()
        sub = ppr[ppr["County"] == county].reset_index(drop=True)
        # Filter ECAF to Eircodes present in this county's PPR slice
        c_ecs = set(sub["Eircode"].fillna("").astype(str).str.replace(r"\s+", "", regex=True).str.upper().str.strip())
        c_ecs.discard("")
        ecaf_c = ecaf_all[ecaf_all["eircode_norm"].isin(c_ecs)] if c_ecs else ecaf_all.iloc[0:0]

        geocoder = HybridLocalGeocoder(
            ecaf_df=ecaf_c,
            addr_df=addr_by_c.get(county, empty_addr),
            streets_df=st_by_c.get(county, empty_st),
            places_df=pl_by_c.get(county, empty_pl),
            rk_df=rk_all,
            county_name=county,
            verbose=False,
        )

        # Deduplicate within county
        work = sub.copy()
        work["geo_addr_key"] = work["Address"].fillna("").astype(str).str.strip()
        work["geo_county_key"] = work["County"].fillna("").astype(str).str.strip()
        work["geo_eircode_key"] = work["Eircode"].fillna("").astype(str).str.strip()
        unique_df = work[["geo_addr_key", "geo_county_key", "geo_eircode_key"]].drop_duplicates().reset_index(drop=True)

        res = [
            geocoder.geocode_one(r.geo_addr_key, r.geo_county_key, r.geo_eircode_key)
            for r in unique_df.itertuples(index=False)
        ]
        res_df = pd.concat([unique_df, pd.DataFrame(res)], axis=1)
        merged = work.merge(res_df, on=["geo_addr_key", "geo_county_key", "geo_eircode_key"], how="left")
        merged = merged.drop(columns=["geo_addr_key", "geo_county_key", "geo_eircode_key"])

        matched_pct = (merged["geo_precision"] != "unmatched").mean() * 100
        fine_pct = merged["geo_precision"].isin(fine_tiers).mean() * 100
        dt_c = time.time() - tc
        print(f"{county:<13} {len(merged):>8,} {len(unique_df):>8,} {matched_pct:>7.1f}% {fine_pct:>7.1f}% {dt_c:>5.1f}s")
        county_summary_rows.append((county, len(merged), matched_pct, fine_pct))
        county_results.append(merged)

        del geocoder, res, res_df, work, unique_df
        gc.collect()

    full = pd.concat(county_results, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(args.out, index=False)

    print("\n" + "=" * 72)
    print(f"ALL-IRELAND GEOCODING REPORT ({len(full):,} sales in {time.time() - t0:.1f}s)")
    print("=" * 72)
    order = [
        "rooftop_eircode",
        "rooftop_address",
        "street_interpolated",
        "rooftop_building",
        "street_exact",
        "estate_or_place",
        "street_fuzzy",
        "townland_centroid",
        "locality_centroid",
        "routing_key_centroid",
        "unmatched",
    ]
    counts = full["geo_precision"].value_counts()
    cum = 0
    for tier in order:
        n = int(counts.get(tier, 0))
        pct = n / len(full) * 100
        cum += n if tier != "unmatched" else 0
        cum_pct = cum / len(full) * 100
        marker = f"(cum {cum_pct:5.1f}%)" if tier != "unmatched" else ""
        print(f"  {tier:<22} {n:>8,}  ({pct:5.1f}%)  {marker}")

    print("-" * 72)
    print(f"  Street / Estate / Townland+: {full['geo_precision'].isin(fine_tiers).sum():>8,} ({full['geo_precision'].isin(fine_tiers).mean()*100:5.1f}%)")
    print(f"  Saved full dataset -> {args.out}")

    if args.export_dashboard:
        export_dashboard_markers(full, year=2025)


if __name__ == "__main__":
    main()
