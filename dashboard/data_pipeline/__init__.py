"""Data pipeline for PPR dashboard."""

from .fetch_data import fetch_ppr_data
from .geocode import EircodeGeocoder
from .process import load_ppr_data, process_for_map, calculate_stats, process_all

__all__ = [
    "fetch_ppr_data",
    "EircodeGeocoder", 
    "load_ppr_data",
    "process_for_map",
    "calculate_stats",
    "process_all",
]

