"""Process PPR data and prepare for dashboard."""

import pandas as pd
import json
from pathlib import Path
from datetime import datetime
import logging

from .geocode import EircodeGeocoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
# Also check parent directory for existing PPR data
PROJECT_ROOT = Path(__file__).parent.parent.parent


def load_ppr_data(filepath: Path = None) -> pd.DataFrame:
    """
    Load and clean the Property Price Register data.
    
    Args:
        filepath: Path to the PPR CSV file
        
    Returns:
        Cleaned pandas DataFrame
    """
    # Try multiple locations for PPR data
    if filepath is None:
        possible_paths = [
            DATA_DIR / "PPR-ALL.csv",
            PROJECT_ROOT / "PPR-ALL" / "PPR-ALL.csv",
        ]
        for path in possible_paths:
            if path.exists():
                filepath = path
                break
        else:
            raise FileNotFoundError(f"PPR data not found. Tried: {possible_paths}")
    
    logger.info(f"Loading PPR data from {filepath}")
    df = pd.read_csv(filepath, encoding='latin-1', low_memory=False)
    
    # Rename columns with special characters
    df = df.rename(columns={
        'Price (\x80)': 'Price',
        'Date of Sale (dd/mm/yyyy)': 'date_of_sale'
    })
    
    # Convert date column
    df['date_of_sale'] = pd.to_datetime(df['date_of_sale'], format='%d/%m/%Y')
    
    # Clean price data
    df['Price'] = (
        df['Price']
        .astype(str)
        .str.replace('€', '', regex=False)
        .str.replace(',', '', regex=False)
        .str.replace('\x80', '', regex=False)
        .str.strip()
        .astype(float)
    )
    
    # Add derived columns
    df['year'] = df['date_of_sale'].dt.year
    df['month'] = df['date_of_sale'].dt.month
    df['month_year'] = df['date_of_sale'].dt.to_period('M')
    
    # Clean Eircode column
    df['Eircode'] = df['Eircode'].fillna('').astype(str).str.strip()
    
    logger.info(f"Loaded {len(df):,} records from {df['year'].min()} to {df['year'].max()}")
    return df


def process_for_map(df: pd.DataFrame, year: int = None, geocoder: EircodeGeocoder = None) -> list:
    """
    Process PPR data for map visualization.
    
    Args:
        df: PPR DataFrame
        year: Filter to specific year (default: latest year)
        geocoder: EircodeGeocoder instance
        
    Returns:
        List of marker dictionaries with coordinates
    """
    if geocoder is None:
        geocoder = EircodeGeocoder()
    
    # Filter by year
    if year is None:
        year = df['year'].max()
    
    df_year = df[df['year'] == year].copy()
    logger.info(f"Processing {len(df_year):,} records for {year}")
    
    # Get unique Eircodes to geocode
    unique_eircodes = df_year[df_year['Eircode'] != '']['Eircode'].unique().tolist()
    logger.info(f"Found {len(unique_eircodes):,} unique Eircodes to geocode")
    
    # Batch geocode all Eircodes
    geocoder.batch_geocode(unique_eircodes)
    
    # Process each record
    markers = []
    geocoded_count = 0
    fallback_count = 0
    failed_count = 0
    
    for idx, row in df_year.iterrows():
        coords = geocoder.geocode_with_fallback(row['Eircode'], row['County'])
        
        if coords is None:
            failed_count += 1
            continue
        
        if coords['source'] == 'eircode':
            geocoded_count += 1
        else:
            fallback_count += 1
        
        marker = {
            'lat': coords['lat'],
            'lng': coords['lng'],
            'price': row['Price'],
            'address': row['Address'],
            'county': row['County'],
            'date': row['date_of_sale'].strftime('%Y-%m-%d'),
            'property_type': row.get('Description of Property', 'Unknown'),
            'size': row.get('Property Size Description', ''),
            'source': coords['source']
        }
        markers.append(marker)
    
    logger.info(f"Processed {len(markers):,} markers: {geocoded_count:,} geocoded, {fallback_count:,} fallback, {failed_count:,} failed")
    return markers


def calculate_stats(df: pd.DataFrame) -> dict:
    """
    Calculate statistics for charts.
    
    Args:
        df: PPR DataFrame
        
    Returns:
        Dictionary of statistics
    """
    stats = {
        'time_series': {},
        'by_county': {},
        'by_property_type': {},
        'price_distribution': {},
        'summary': {}
    }
    
    # Time series data (monthly)
    monthly = df.groupby(df['date_of_sale'].dt.to_period('M')).agg({
        'Price': ['count', 'sum', 'mean', 'median']
    }).reset_index()
    monthly.columns = ['month', 'count', 'total_value', 'mean_price', 'median_price']
    monthly['month'] = monthly['month'].astype(str)
    stats['time_series'] = monthly.to_dict('records')
    
    # By county
    county_stats = df.groupby('County').agg({
        'Price': ['count', 'sum', 'mean', 'median']
    }).reset_index()
    county_stats.columns = ['county', 'count', 'total_value', 'mean_price', 'median_price']
    stats['by_county'] = county_stats.to_dict('records')
    
    # By property type
    if 'Description of Property' in df.columns:
        type_stats = df.groupby('Description of Property').agg({
            'Price': ['count', 'mean']
        }).reset_index()
        type_stats.columns = ['property_type', 'count', 'mean_price']
        stats['by_property_type'] = type_stats.to_dict('records')
    
    # Price distribution (percentiles)
    percentiles = [5, 10, 25, 50, 75, 90, 95, 99]
    stats['price_distribution'] = {
        f'p{p}': float(df['Price'].quantile(p/100)) for p in percentiles
    }
    
    # Summary stats
    stats['summary'] = {
        'total_sales': int(len(df)),
        'total_value': float(df['Price'].sum()),
        'mean_price': float(df['Price'].mean()),
        'median_price': float(df['Price'].median()),
        'min_price': float(df['Price'].min()),
        'max_price': float(df['Price'].max()),
        'date_range': {
            'start': df['date_of_sale'].min().strftime('%Y-%m-%d'),
            'end': df['date_of_sale'].max().strftime('%Y-%m-%d')
        },
        'years': sorted(df['year'].unique().tolist()),
        'counties': sorted(df['County'].unique().tolist())
    }
    
    return stats


def process_all(year: int = None, skip_geocoding: bool = False):
    """
    Main processing pipeline.
    
    Args:
        year: Year to process for map (default: latest)
        skip_geocoding: Skip geocoding step (use cached data only)
    """
    # Load data
    df = load_ppr_data()
    
    # Save processed parquet (full dataset)
    parquet_path = DATA_DIR / "ppr_processed.parquet"
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Saved processed data to {parquet_path}")
    
    # Calculate and save stats
    stats = calculate_stats(df)
    stats_path = DATA_DIR / "stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved stats to {stats_path}")
    
    # Process for map (specific year)
    if not skip_geocoding:
        geocoder = EircodeGeocoder()
        markers = process_for_map(df, year=year, geocoder=geocoder)
        
        markers_path = DATA_DIR / "map_markers.json"
        with open(markers_path, 'w') as f:
            json.dump(markers, f)
        logger.info(f"Saved {len(markers):,} markers to {markers_path}")
    
    logger.info("Processing complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Process PPR data for dashboard")
    parser.add_argument("--year", type=int, help="Year to process for map")
    parser.add_argument("--skip-geocoding", action="store_true", help="Skip geocoding step")
    args = parser.parse_args()
    
    process_all(year=args.year, skip_geocoding=args.skip_geocoding)

