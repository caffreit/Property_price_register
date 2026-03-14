"""Utility functions for Property Price Register analysis."""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def gini_coefficient(array: np.ndarray) -> float:
    """
    Calculate the Gini coefficient of a numpy array.
    
    The Gini coefficient measures inequality, ranging from 0 (perfect equality)
    to 1 (perfect inequality).
    
    Args:
        array: 1D numpy array of values
        
    Returns:
        Gini coefficient as a float
    """
    array = np.asarray(array).flatten()
    if len(array) == 0:
        return 0.0
    
    # Handle negative values
    if np.amin(array) < 0:
        array = array - np.amin(array)
    
    # Avoid zero values
    array = array + 1e-10
    
    # Sort values
    array = np.sort(array)
    
    # Calculate Gini
    n = len(array)
    index = np.arange(1, n + 1)
    return (np.sum((2 * index - n - 1) * array)) / (n * np.sum(array))


def gini_mad(array: np.ndarray) -> float:
    """
    Calculate Gini coefficient using mean absolute difference method.
    
    Args:
        array: 1D numpy array of values
        
    Returns:
        Gini coefficient as a float
    """
    array = np.asarray(array).flatten()
    if len(array) == 0:
        return 0.0
    
    # Mean absolute difference
    mad = np.abs(np.subtract.outer(array, array)).mean()
    # Relative mean absolute difference
    rmad = mad / np.mean(array)
    # Gini coefficient
    return 0.5 * rmad


def lorenz_curve(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the Lorenz curve values.
    
    Args:
        values: Array of values to compute Lorenz curve for
        
    Returns:
        Tuple of (population_points, lorenz_points)
    """
    sorted_values = np.sort(values)
    cum_values = np.cumsum(sorted_values)
    lorenz_points = np.insert(cum_values, 0, 0)
    lorenz_points = lorenz_points / lorenz_points[-1]
    population_points = np.linspace(0, 1, len(lorenz_points))
    return population_points, lorenz_points


def assign_quintiles(prices: pd.Series) -> pd.Series:
    """
    Assign quintile labels to price values.
    
    Args:
        prices: Series of price values
        
    Returns:
        Series of quintile labels
    """
    quintile_labels = [
        '0-20th percentile',
        '20-40th percentile',
        '40-60th percentile',
        '60-80th percentile',
        '80-100th percentile'
    ]
    
    quintile_bounds = [prices.quantile(i/5) for i in range(6)]
    
    return pd.cut(
        prices,
        bins=quintile_bounds,
        labels=quintile_labels,
        include_lowest=True
    )


def assign_percentile_range(prices: pd.Series) -> pd.Series:
    """
    Assign percentile range labels (5%, 5-50%, 50-95%, top 5%).
    
    Args:
        prices: Series of price values
        
    Returns:
        Series of percentile range labels
    """
    p05 = prices.quantile(0.05)
    p50 = prices.quantile(0.50)
    p95 = prices.quantile(0.95)
    
    conditions = [
        (prices <= p05),
        (prices > p05) & (prices <= p50),
        (prices > p50) & (prices <= p95),
        (prices > p95)
    ]
    choices = ['Bottom 5%', '5-50th percentile', '50-95th percentile', 'Top 5%']
    
    return pd.Series(np.select(conditions, choices), index=prices.index)


def smooth_series(series: pd.Series, window: int = 51, poly_order: int = 3) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing to a series.
    
    Args:
        series: Time series data
        window: Window length for smoothing (must be odd)
        poly_order: Polynomial order for smoothing
        
    Returns:
        Smoothed array
    """
    # Ensure window length is valid
    window_length = min(window, len(series) - (len(series) % 2) - 1)
    if window_length < poly_order + 2:
        return series.values
    
    return savgol_filter(series.values, window_length, poly_order)


def calculate_monthly_percentiles(
    df: pd.DataFrame, 
    percentiles: list[float] = [0.05, 0.50, 0.95]
) -> pd.DataFrame:
    """
    Calculate price percentiles for each month.
    
    Args:
        df: DataFrame with 'date_of_sale' and 'Price' columns
        percentiles: List of percentile values to calculate
        
    Returns:
        DataFrame with percentiles for each month
    """
    return calculate_period_percentiles(df=df, percentiles=percentiles, freq="M")


def calculate_period_percentiles(
    df: pd.DataFrame,
    percentiles: list[float] = [0.05, 0.50, 0.95],
    freq: str = "M",
) -> pd.DataFrame:
    """
    Calculate price percentiles for each time period.

    Args:
        df: DataFrame with 'date_of_sale' and 'Price' columns
        percentiles: List of percentile values to calculate
        freq: Frequency string ('M' for monthly, 'Q' for quarterly, 'Y' for yearly, etc.)

    Returns:
        DataFrame with percentiles for each period, indexed by timestamp (period start).
    """
    period_index = df["date_of_sale"].dt.to_period(freq)

    period_percentiles = (
        df.groupby(period_index)["Price"]
        .apply(lambda x: pd.Series({f"{int(p*100)}th": x.quantile(p) for p in percentiles}))
        .unstack()
    )

    # Convert PeriodIndex to timestamps (period start)
    if isinstance(period_percentiles.index, pd.PeriodIndex):
        period_percentiles.index = period_percentiles.index.to_timestamp()
    else:
        period_percentiles.index = pd.to_datetime(period_percentiles.index)

    return period_percentiles


def calculate_time_aggregations(
    df: pd.DataFrame, 
    freq: str = 'M'
) -> tuple[pd.Series, pd.Series]:
    """
    Calculate count and sum aggregations by time period.
    
    Args:
        df: DataFrame with 'date_of_sale' and 'Price' columns
        freq: Frequency string ('M' for monthly, 'Y' for yearly, 'Q' for quarterly)
        
    Returns:
        Tuple of (counts, sales_totals) as Series
    """
    period_col = df['date_of_sale'].dt.to_period(freq)
    
    counts = df.groupby(period_col).size()
    sales = df.groupby(period_col)['Price'].sum()
    
    # Convert period index to datetime
    counts.index = counts.index.astype(str).map(pd.to_datetime)
    sales.index = sales.index.astype(str).map(pd.to_datetime)
    
    return counts, sales

