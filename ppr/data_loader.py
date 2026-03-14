"""Data loading and cleaning for Property Price Register analysis."""

import pandas as pd
from pathlib import Path


def load_ppr_data(filepath: str = "PPR_ALL/PPR_ALL.csv") -> pd.DataFrame:
    """
    Load and clean the Property Price Register data.
    
    Args:
        filepath: Path to the PPR CSV file
        
    Returns:
        Cleaned pandas DataFrame
    """
    df = pd.read_csv(filepath, encoding='latin-1', low_memory=False)
    
    # Rename columns with special characters
    df = df.rename(columns={
        'Price (\x80)': 'Price',
        'Date of Sale (dd/mm/yyyy)': 'date_of_sale'
    })
    
    # Convert date column
    df['date_of_sale'] = pd.to_datetime(df['date_of_sale'], format='%d/%m/%Y')
    
    # Clean price data - remove currency symbols and convert to float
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
    df['month_year'] = df['date_of_sale'].dt.to_period('M')
    
    return df


def get_price_range_bins():
    """Return standard price range bins and labels."""
    bins = [0, 100_000, 300_000, 500_000, 1_000_000, float('inf')]
    labels = ['0-100k', '100k-300k', '300k-500k', '500k-1M', '1M+']
    return bins, labels


def add_price_range(df: pd.DataFrame) -> pd.DataFrame:
    """Add price_range column to DataFrame."""
    bins, labels = get_price_range_bins()
    df['price_range'] = pd.cut(df['Price'], bins=bins, labels=labels)
    return df


if __name__ == "__main__":
    # Test the loader
    df = load_ppr_data()
    print(f"Loaded {len(df):,} records")
    print(f"Date range: {df['date_of_sale'].min()} to {df['date_of_sale'].max()}")
    print(f"Columns: {list(df.columns)}")

