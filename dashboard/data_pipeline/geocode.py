"""Geocoding utilities for Eircode to lat/lng conversion."""

import json
import time
import random
import requests
from pathlib import Path
from typing import Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_FILE = DATA_DIR / "eircode_cache.json"
CENTROIDS_FILE = DATA_DIR / "county_centroids.json"

# Nominatim rate limit: 1 request per second
NOMINATIM_DELAY = 1.1  # seconds between requests
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "PPR-Dashboard/1.0 (Property Price Register visualization)"


class EircodeGeocoder:
    """Geocoder for Irish Eircodes using OpenStreetMap Nominatim with caching."""
    
    def __init__(self, cache_file: Path = CACHE_FILE):
        self.cache_file = cache_file
        self.cache = self._load_cache()
        self.county_centroids = self._load_centroids()
        self._last_request_time = 0
        
    def _load_cache(self) -> dict:
        """Load geocode cache from file."""
        if self.cache_file.exists():
            with open(self.cache_file, 'r') as f:
                cache = json.load(f)
                logger.info(f"Loaded {len(cache)} cached Eircodes")
                return cache
        return {}
    
    def _save_cache(self):
        """Save geocode cache to file."""
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f, indent=2)
        logger.info(f"Saved {len(self.cache)} Eircodes to cache")
    
    def _load_centroids(self) -> dict:
        """Load county centroids from file."""
        if CENTROIDS_FILE.exists():
            with open(CENTROIDS_FILE, 'r') as f:
                return json.load(f)
        logger.warning("County centroids file not found")
        return {}
    
    def _rate_limit(self):
        """Enforce rate limiting for Nominatim API."""
        elapsed = time.time() - self._last_request_time
        if elapsed < NOMINATIM_DELAY:
            time.sleep(NOMINATIM_DELAY - elapsed)
        self._last_request_time = time.time()
    
    def _normalize_eircode(self, eircode: str) -> str:
        """Normalize Eircode format (remove spaces, uppercase)."""
        if not eircode:
            return ""
        return eircode.replace(" ", "").upper().strip()
    
    def geocode_eircode(self, eircode: str) -> Optional[dict]:
        """
        Geocode a single Eircode using Nominatim.
        
        Args:
            eircode: Irish Eircode (e.g., 'D05VX09' or 'D05 VX09')
            
        Returns:
            Dict with 'lat' and 'lng' keys, or None if geocoding failed
        """
        eircode = self._normalize_eircode(eircode)
        if not eircode:
            return None
        
        # Check cache first
        if eircode in self.cache:
            return self.cache[eircode]
        
        # Rate limit
        self._rate_limit()
        
        # Format Eircode with space for Nominatim (D05 VX09 format)
        formatted_eircode = f"{eircode[:3]} {eircode[3:]}" if len(eircode) == 7 else eircode
        
        try:
            response = requests.get(
                NOMINATIM_URL,
                params={
                    "postalcode": formatted_eircode,
                    "country": "Ireland",
                    "format": "json",
                    "limit": 1
                },
                headers={"User-Agent": USER_AGENT},
                timeout=10
            )
            response.raise_for_status()
            
            results = response.json()
            if results:
                result = {
                    "lat": float(results[0]["lat"]),
                    "lng": float(results[0]["lon"])
                }
                self.cache[eircode] = result
                return result
            
            # Mark as failed in cache to avoid retrying
            self.cache[eircode] = None
            return None
            
        except Exception as e:
            logger.warning(f"Failed to geocode {eircode}: {e}")
            return None
    
    def get_county_fallback(self, county: str, jitter_km: float = 8.0) -> Optional[dict]:
        """
        Get coordinates for a county centroid with random jitter.
        
        Args:
            county: County name
            jitter_km: Random jitter radius in kilometers
            
        Returns:
            Dict with 'lat' and 'lng' keys, or None if county not found
        """
        if county not in self.county_centroids:
            # Try case-insensitive match
            county_lower = county.lower()
            for name, coords in self.county_centroids.items():
                if name.lower() == county_lower:
                    county = name
                    break
            else:
                logger.warning(f"County not found: {county}")
                return None
        
        centroid = self.county_centroids[county]
        
        # Add random jitter (approximately jitter_km in each direction)
        # 1 degree latitude ≈ 111 km
        # 1 degree longitude ≈ 111 * cos(lat) km ≈ 70 km at Ireland's latitude
        lat_jitter = random.uniform(-jitter_km/111, jitter_km/111)
        lng_jitter = random.uniform(-jitter_km/70, jitter_km/70)
        
        return {
            "lat": centroid["lat"] + lat_jitter,
            "lng": centroid["lng"] + lng_jitter
        }
    
    def geocode_with_fallback(self, eircode: str, county: str) -> Optional[dict]:
        """
        Geocode an Eircode, falling back to county centroid if needed.
        
        Args:
            eircode: Eircode (may be empty)
            county: County name for fallback
            
        Returns:
            Dict with 'lat', 'lng', and 'source' keys
        """
        eircode = self._normalize_eircode(eircode)
        
        # Try Eircode first
        if eircode:
            result = self.geocode_eircode(eircode)
            if result:
                return {**result, "source": "eircode"}
        
        # Fall back to county centroid
        result = self.get_county_fallback(county)
        if result:
            return {**result, "source": "county_centroid"}
        
        return None
    
    def batch_geocode(self, eircodes: list, save_interval: int = 100) -> dict:
        """
        Geocode a batch of Eircodes.
        
        Args:
            eircodes: List of unique Eircodes to geocode
            save_interval: Save cache every N geocodes
            
        Returns:
            Dict mapping Eircodes to coordinates
        """
        results = {}
        new_geocodes = 0
        
        # Filter to only Eircodes not in cache
        to_geocode = [e for e in eircodes if self._normalize_eircode(e) not in self.cache]
        logger.info(f"Geocoding {len(to_geocode)} new Eircodes ({len(eircodes) - len(to_geocode)} cached)")
        
        for i, eircode in enumerate(eircodes):
            normalized = self._normalize_eircode(eircode)
            if not normalized:
                continue
                
            if normalized in self.cache:
                results[normalized] = self.cache[normalized]
            else:
                result = self.geocode_eircode(eircode)
                results[normalized] = result
                new_geocodes += 1
                
                if new_geocodes % save_interval == 0:
                    self._save_cache()
                    logger.info(f"Progress: {i+1}/{len(eircodes)} ({new_geocodes} new)")
        
        # Final save
        if new_geocodes > 0:
            self._save_cache()
        
        return results


if __name__ == "__main__":
    # Test geocoding
    geocoder = EircodeGeocoder()
    
    # Test with a known Eircode
    test_eircodes = ["D05VX09", "D02X285", "T12AB34"]
    for eircode in test_eircodes:
        result = geocoder.geocode_eircode(eircode)
        print(f"{eircode}: {result}")
    
    # Test fallback
    result = geocoder.get_county_fallback("Dublin")
    print(f"Dublin centroid (with jitter): {result}")

