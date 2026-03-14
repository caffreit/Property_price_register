"""Property Price Register Analysis Package.

A refactored analysis toolkit for Irish Property Price Register data.

Modules:
    - data_loader: Load and clean PPR data
    - utils: Utility functions (Gini coefficient, Lorenz curve, etc.)
    - visualization: Reusable plotting functions
    - price_analysis: Price and county-level analysis
    - category_analysis: Analysis by property categories
"""

from .data_loader import load_ppr_data, add_price_range, get_price_range_bins
from .utils import (
    gini_coefficient,
    gini_mad,
    lorenz_curve,
    assign_quintiles,
    assign_percentile_range,
    smooth_series,
    calculate_monthly_percentiles,
    calculate_period_percentiles,
    calculate_time_aggregations,
)
from .price_analysis import run_price_analysis, run_county_analysis
from .category_analysis import run_category_analysis

__version__ = "1.0.0"
__all__ = [
    # Data loading
    "load_ppr_data",
    "add_price_range",
    "get_price_range_bins",
    # Utils
    "gini_coefficient",
    "gini_mad",
    "lorenz_curve",
    "assign_quintiles",
    "assign_percentile_range",
    "smooth_series",
    "calculate_monthly_percentiles",
    "calculate_period_percentiles",
    "calculate_time_aggregations",
    # Analysis runners
    "run_price_analysis",
    "run_county_analysis",
    "run_category_analysis",
]

