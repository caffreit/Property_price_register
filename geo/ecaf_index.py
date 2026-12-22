"""Build a fast local Parquet index from the ECAF eircodes.csv file."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from .normalize import normalize_eircode, normalize_street, normalize_text, normalize_house_number

DEFAULT_EIRCODES_CSV = Path(
    "/media/ivan/58B23B97B23B7918/Users/Admin/Projects/Property_price_register/eircodes.csv"
)
DEFAULT_CACHE_DIR = Path(__file__).parent.parent / "geo_cache"

# Dublin routing keys (Dublin city D01-D24, D6W + County Dublin K/A keys)
DUBLIN_ROUTING_KEYS = {
    *(f"D{i:02d}" for i in range(1, 25)),
    "D6W",
    "A41", "A42", "A45", "A94", "A96", "A98",
    "K32", "K34", "K36", "K45", "K56", "K67", "K78",
}

ECAF_COLS = [
    "EIRCODE",
    "SUB_BUILDING_NAME",
    "BUILDING_NAME",
    "BUILDING_NUMBER",
    "BUILDING_GROUP_NAME",
    "PRIMARY_THOROUGHFARE",
    "SECONDARY_THOROUGHFARE",
    "PRIMARY_LOCALITY",
    "SECONDARY_LOCALITY",
    "TERTIARY_LOCALITY",
    "POST_COUNTY",
]


def build_ecaf_index(
    csv_path: Path = DEFAULT_EIRCODES_CSV,
    output_path: Path = DEFAULT_CACHE_DIR / "ecaf_dublin.parquet",
    dublin_only: bool = True,
    keep_eircodes: set[str] | None = None,
    chunksize: int = 250_000,
) -> Path:
    """Stream eircodes.csv in chunks and write a normalized Parquet index."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[pd.DataFrame] = []
    total_read = 0
    total_kept = 0

    for chunk in pd.read_csv(
        csv_path,
        usecols=ECAF_COLS,
        dtype=str,
        chunksize=chunksize,
        low_memory=False,
    ):
        total_read += len(chunk)
        chunk = chunk.fillna("")
        chunk["eircode_norm"] = chunk["EIRCODE"].str.replace(r"\s+", "", regex=True).str.upper().str.strip()
        chunk["routing_key"] = chunk["eircode_norm"].str[:3]

        if keep_eircodes is not None:
            chunk = chunk[chunk["eircode_norm"].isin(keep_eircodes)]
        elif dublin_only:
            mask = (
                chunk["routing_key"].isin(DUBLIN_ROUTING_KEYS)
                | chunk["POST_COUNTY"].str.upper().str.contains("DUBLIN", na=False)
                | chunk["PRIMARY_LOCALITY"].str.upper().str.startswith("DUBLIN", na=False)
            )
            chunk = chunk[mask]

        if not chunk.empty:
            total_kept += len(chunk)
            chunks.append(chunk)

    if not chunks:
        raise ValueError("No rows matched filter while building ECAF index.")

    df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(subset=["eircode_norm"], keep="first")

    # Add normalized matching columns
    df["house_num_norm"] = df["BUILDING_NUMBER"].map(normalize_house_number)
    df["street_norm"] = df["PRIMARY_THOROUGHFARE"].map(normalize_street)
    df["street2_norm"] = df["SECONDARY_THOROUGHFARE"].map(normalize_street)
    df["group_norm"] = df["BUILDING_GROUP_NAME"].map(normalize_street)
    df["building_norm"] = df["BUILDING_NAME"].map(normalize_text)
    df["loc1_norm"] = df["PRIMARY_LOCALITY"].map(normalize_text)
    df["loc2_norm"] = df["SECONDARY_LOCALITY"].map(normalize_text)
    df["loc3_norm"] = df["TERTIARY_LOCALITY"].map(normalize_text)

    df.to_parquet(output_path, index=False)
    print(f"ECAF index built: read {total_read:,} -> kept {len(df):,} unique Eircodes -> {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build local ECAF Parquet index")
    parser.add_argument("--csv", type=Path, default=DEFAULT_EIRCODES_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_CACHE_DIR / "ecaf_dublin.parquet")
    parser.add_argument("--all", action="store_true", help="Include all of Ireland instead of Dublin only")
    parser.add_argument("--ppr-filter", type=Path, default=None, help="Filter to Eircodes present in this PPR parquet")
    args = parser.parse_args()
    keep = None
    if args.ppr_filter is not None:
        ppr = pd.read_parquet(args.ppr_filter, columns=["Eircode"])
        keep = set(ppr["Eircode"].fillna("").astype(str).str.replace(r"\s+", "", regex=True).str.upper().str.strip())
        keep.discard("")
        print(f"Filtering ECAF to {len(keep):,} unique Eircodes from {args.ppr_filter}")
    build_ecaf_index(csv_path=args.csv, output_path=args.out, dublin_only=not args.all, keep_eircodes=keep)
