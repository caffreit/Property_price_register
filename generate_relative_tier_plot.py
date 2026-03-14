#!/usr/bin/env python3
"""
Generate the "second-hand sales by relative price tier" plot.

This avoids running the full analysis pipeline (which can be slow) and instead:
1) Loads the PPR dataset
2) Filters to <= 2025-12-31
3) Saves the plot to plots/secondhand_sales_relative_tiers_Q.png
"""

from pathlib import Path
import pandas as pd

from ppr.data_loader import load_ppr_data
from ppr.visualization import plot_secondhand_sales_by_relative_price_tier


def main():
    project_root = Path(__file__).parent

    # Prefer parquet (much faster to load) if available
    parquet_path = project_root / "dashboard" / "data" / "ppr_processed.parquet"
    csv_path = project_root / "PPR-ALL" / "PPR-ALL.csv"
    output_dir = project_root / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    if parquet_path.exists():
        print(f"Loading parquet from: {parquet_path}")
        # Only load the columns required for this plot
        cols = ["date_of_sale", "Price", "Description of Property", "Not Full Market Price"]
        try:
            df = pd.read_parquet(parquet_path, columns=cols)
        except TypeError:
            # Older parquet engines may not support column selection
            df = pd.read_parquet(parquet_path)
    else:
        print(f"Parquet not found, loading CSV from: {csv_path}")
        df = load_ppr_data(str(csv_path))

    cutoff_date = pd.Timestamp("2025-12-31")
    df = df[df["date_of_sale"] <= cutoff_date]
    print(f"Filtered to {len(df):,} records up to {cutoff_date.date()}")

    fig = plot_secondhand_sales_by_relative_price_tier(df, freq="Q")
    out_path = output_dir / "secondhand_sales_relative_tiers_Q.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

