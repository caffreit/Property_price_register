"""API routes for PPR Dashboard."""

from fastapi import APIRouter, Query
from typing import Optional, List

from .data_service import get_data_service

router = APIRouter(prefix="/api", tags=["api"])


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@router.get("/counties")
async def get_counties():
    """Get list of all counties."""
    service = get_data_service()
    return {"counties": service.get_counties()}


@router.get("/years")
async def get_years():
    """Get list of all years in the data."""
    service = get_data_service()
    return {"years": service.get_years()}


@router.get("/property-types")
async def get_property_types():
    """Get list of property types."""
    service = get_data_service()
    return {"property_types": service.get_property_types()}


@router.get("/markers")
async def get_markers(
    counties: Optional[str] = Query(None, description="Comma-separated list of counties"),
    price_min: Optional[float] = Query(None, description="Minimum price"),
    price_max: Optional[float] = Query(None, description="Maximum price"),
    property_types: Optional[str] = Query(None, description="Comma-separated property types"),
    limit: int = Query(50000, description="Maximum markers to return")
):
    """Get filtered map markers."""
    service = get_data_service()
    
    # Parse comma-separated values
    county_list = counties.split(",") if counties else None
    type_list = property_types.split(",") if property_types else None
    
    markers = service.get_markers(
        counties=county_list,
        price_min=price_min,
        price_max=price_max,
        property_types=type_list,
        limit=limit
    )
    
    return {
        "markers": markers,
        "count": len(markers),
        "truncated": len(markers) >= limit
    }


@router.get("/stats/summary")
async def get_summary_stats():
    """Get summary statistics."""
    service = get_data_service()
    stats = service.stats
    return stats.get("summary", {})


@router.get("/stats/time-series")
async def get_time_series(
    counties: Optional[str] = Query(None, description="Comma-separated list of counties"),
    property_types: Optional[str] = Query(None, description="Comma-separated property types")
):
    """Get time series data for charts."""
    service = get_data_service()
    
    county_list = counties.split(",") if counties else None
    type_list = property_types.split(",") if property_types else None
    
    data = service.get_time_series(
        counties=county_list,
        property_types=type_list
    )
    
    return {"data": data}


@router.get("/stats/by-county")
async def get_county_stats(
    year: Optional[int] = Query(None, description="Filter by year")
):
    """Get statistics by county."""
    service = get_data_service()
    data = service.get_county_stats(year=year)
    return {"data": data}


@router.get("/stats/price-distribution")
async def get_price_distribution(
    counties: Optional[str] = Query(None, description="Comma-separated list of counties"),
    year: Optional[int] = Query(None, description="Filter by year")
):
    """Get price distribution percentiles."""
    service = get_data_service()
    
    county_list = counties.split(",") if counties else None
    
    data = service.get_price_percentiles(
        counties=county_list,
        year=year
    )
    
    return {"data": data}


@router.get("/stats/seasonality")
async def get_seasonality():
    """Get monthly seasonality data."""
    service = get_data_service()
    data = service.get_seasonality()
    return {"data": data}

