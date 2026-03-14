#!/usr/bin/env python3
"""
Property Price Register Analysis - Main Entry Point

This script runs comprehensive analysis on Irish Property Price Register data.

Usage:
    python main.py                    # Run all analyses
    python main.py --price            # Run only price analysis
    python main.py --county           # Run only county analysis  
    python main.py --category         # Run only category analysis
    python main.py --save             # Save plots to 'plots/' directory
    python main.py --data path/to/csv # Use custom data path
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# Add the project root to the path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from ppr import (
    load_ppr_data,
    run_price_analysis,
    run_county_analysis,
    run_category_analysis,
)


def main():
    parser = argparse.ArgumentParser(
        description="Property Price Register Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py                     Run all analyses
    python main.py --price --county    Run price and county analyses
    python main.py --save --output figs  Save plots to 'figs/' directory
        """
    )
    
    parser.add_argument(
        "--data", "-d",
        type=str,
        default="PPR_ALL/PPR_ALL.csv",
        help="Path to the PPR CSV file (default: PPR_ALL/PPR_ALL.csv)"
    )
    
    parser.add_argument(
        "--price", "-p",
        action="store_true",
        help="Run price analysis"
    )
    
    parser.add_argument(
        "--county", "-c",
        action="store_true",
        help="Run county analysis"
    )
    
    parser.add_argument(
        "--category", "-g",
        action="store_true",
        help="Run category analysis (VAT, Property Type, etc.)"
    )
    
    parser.add_argument(
        "--save", "-s",
        action="store_true",
        help="Save plots to files instead of displaying"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="plots",
        help="Output directory for saved plots (default: plots)"
    )
    
    args = parser.parse_args()
    
    # If no specific analysis is selected, run all
    run_all = not (args.price or args.county or args.category)
    
    # Load data
    print("Loading Property Price Register data...")
    try:
        df = load_ppr_data(args.data)
        print(f"Loaded {len(df):,} records")
        
        # Filter data to December 31, 2025
        cutoff_date = pd.Timestamp('2025-12-31')
        df = df[df['date_of_sale'] <= cutoff_date]
        print(f"Filtered to {len(df):,} records up to {cutoff_date.date()}")
        print(f"Date range: {df['date_of_sale'].min().date()} to {df['date_of_sale'].max().date()}")
    except FileNotFoundError:
        print(f"Error: Data file not found at '{args.data}'")
        print("Please ensure the PPR data file exists.")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)
    
    # Run requested analyses
    if run_all or args.price:
        run_price_analysis(df, save_plots=args.save, output_dir=args.output)
    
    if run_all or args.county:
        run_county_analysis(df, save_plots=args.save, output_dir=args.output)
    
    if run_all or args.category:
        run_category_analysis(df, save_plots=args.save, output_dir=args.output)
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    if args.save:
        print(f"Plots saved to: {args.output}/")
    print("=" * 60)


if __name__ == "__main__":
    main()

