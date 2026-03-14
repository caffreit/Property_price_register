"""Data service for loading and filtering PPR data."""

import json
import pandas as pd
from pathlib import Path
from typing import Optional, List
from functools import lru_cache
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"


class DataService:
    """Service for loading and querying PPR data."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._df = None
        self._markers = None
        self._stats = None
        self._load_data()
    
    def _load_data(self):
        """Load all data files into memory."""
        # Load parquet if available
        parquet_path = DATA_DIR / "ppr_processed.parquet"
        if parquet_path.exists():
            logger.info(f"Loading data from {parquet_path}")
            self._df = pd.read_parquet(parquet_path)
            logger.info(f"Loaded {len(self._df):,} records")
        else:
            logger.warning("Processed parquet not found. Run data pipeline first.")
            self._df = pd.DataFrame()
        
        # Load map markers
        markers_path = DATA_DIR / "map_markers.json"
        if markers_path.exists():
            with open(markers_path, 'r') as f:
                self._markers = json.load(f)
            logger.info(f"Loaded {len(self._markers):,} map markers")
        else:
            logger.warning("Map markers not found. Run data pipeline first.")
            self._markers = []
        
        # Load stats
        stats_path = DATA_DIR / "stats.json"
        if stats_path.exists():
            with open(stats_path, 'r') as f:
                self._stats = json.load(f)
            logger.info("Loaded statistics")
        else:
            self._stats = {}
    
    def reload_data(self):
        """Reload all data from disk."""
        self._initialized = False
        self._load_data()
        self._initialized = True
    
    @property
    def df(self) -> pd.DataFrame:
        return self._df
    
    @property
    def stats(self) -> dict:
        return self._stats
    
    def get_counties(self) -> List[str]:
        """Get list of all counties."""
        if self._stats and 'summary' in self._stats:
            return self._stats['summary'].get('counties', [])
        if not self._df.empty:
            return sorted(self._df['County'].unique().tolist())
        return []
    
    def get_years(self) -> List[int]:
        """Get list of all years."""
        if self._stats and 'summary' in self._stats:
            return self._stats['summary'].get('years', [])
        if not self._df.empty:
            return sorted(self._df['year'].unique().tolist())
        return []
    
    def get_property_types(self) -> List[str]:
        """Get list of property types."""
        if not self._df.empty and 'Description of Property' in self._df.columns:
            return sorted(self._df['Description of Property'].dropna().unique().tolist())
        return []
    
    def get_markers(
        self,
        counties: Optional[List[str]] = None,
        price_min: Optional[float] = None,
        price_max: Optional[float] = None,
        property_types: Optional[List[str]] = None,
        limit: int = 50000
    ) -> List[dict]:
        """
        Get filtered map markers.
        
        Args:
            counties: Filter by counties
            price_min: Minimum price
            price_max: Maximum price
            property_types: Filter by property types
            limit: Maximum number of markers to return
            
        Returns:
            List of marker dictionaries
        """
        markers = self._markers
        
        if not markers:
            return []
        
        # Apply filters
        filtered = []
        for m in markers:
            # County filter
            if counties and m.get('county') not in counties:
                continue
            
            # Price filter
            price = m.get('price', 0)
            if price_min is not None and price < price_min:
                continue
            if price_max is not None and price > price_max:
                continue
            
            # Property type filter
            if property_types and m.get('property_type') not in property_types:
                continue
            
            filtered.append(m)
            
            if len(filtered) >= limit:
                break
        
        return filtered
    
    def get_time_series(
        self,
        counties: Optional[List[str]] = None,
        property_types: Optional[List[str]] = None
    ) -> List[dict]:
        """Get time series data, optionally filtered."""
        if self._df.empty:
            return []
        
        df = self._df.copy()
        
        # Apply filters
        if counties:
            df = df[df['County'].isin(counties)]
        if property_types and 'Description of Property' in df.columns:
            df = df[df['Description of Property'].isin(property_types)]
        
        if df.empty:
            return []
        
        # Aggregate by month
        monthly = df.groupby(df['date_of_sale'].dt.to_period('M')).agg({
            'Price': ['count', 'sum', 'mean', 'median']
        }).reset_index()
        monthly.columns = ['month', 'count', 'total_value', 'mean_price', 'median_price']
        monthly['month'] = monthly['month'].astype(str)
        
        return monthly.to_dict('records')
    
    def get_county_stats(
        self,
        year: Optional[int] = None
    ) -> List[dict]:
        """Get statistics by county."""
        if self._df.empty:
            return []
        
        df = self._df.copy()
        
        if year:
            df = df[df['year'] == year]
        
        if df.empty:
            return []
        
        county_stats = df.groupby('County').agg({
            'Price': ['count', 'sum', 'mean', 'median']
        }).reset_index()
        county_stats.columns = ['county', 'count', 'total_value', 'mean_price', 'median_price']
        
        return county_stats.to_dict('records')
    
    def get_price_percentiles(
        self,
        counties: Optional[List[str]] = None,
        year: Optional[int] = None
    ) -> dict:
        """Get price distribution percentiles."""
        if self._df.empty:
            return {}
        
        df = self._df.copy()
        
        if counties:
            df = df[df['County'].isin(counties)]
        if year:
            df = df[df['year'] == year]
        
        if df.empty:
            return {}
        
        percentiles = [5, 10, 25, 50, 75, 90, 95, 99]
        return {
            f'p{p}': float(df['Price'].quantile(p/100)) for p in percentiles
        }
    
    def get_seasonality(self) -> List[dict]:
        """Get monthly seasonality data."""
        if self._df.empty:
            return []
        
        df = self._df.copy()
        df['month'] = df['date_of_sale'].dt.month
        
        monthly = df.groupby('month').agg({
            'Price': ['count', 'mean']
        }).reset_index()
        monthly.columns = ['month', 'avg_count', 'avg_price']
        
        # Normalize counts by number of years
        n_years = df['year'].nunique()
        monthly['avg_count'] = monthly['avg_count'] / n_years
        
        return monthly.to_dict('records')


# Singleton instance
def get_data_service() -> DataService:
    """Get the singleton DataService instance."""
    return DataService()

