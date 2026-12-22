"""Extract local geocoding tables (addresses, streets, places, routing keys) from an OSM PBF file."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import osmium
import pandas as pd

from .normalize import (
    normalize_eircode,
    normalize_house_number,
    normalize_street,
    normalize_text,
)

DEFAULT_PBF = Path(__file__).parent.parent / "geo_cache" / "ireland-latest.osm.pbf"
DEFAULT_OUT_DIR = Path(__file__).parent.parent / "geo_cache" / "osm_dublin"

# Generous bounding box covering all of County Dublin + immediate commuter border
DUBLIN_BBOX = (53.15, -6.60, 53.66, -5.95)  # (min_lat, min_lon, max_lat, max_lon)

_PLACE_TYPES = {
    "suburb", "quarter", "neighbourhood", "neighborhood", "village", "town",
    "hamlet", "locality", "city_district", "borough", "isolated_dwelling",
}

_HIGHWAY_TYPES = {
    "residential", "unclassified", "tertiary", "secondary", "primary", "trunk",
    "living_street", "pedestrian", "service", "road", "track",
}


def _in_bbox(lat: float, lon: float, bbox: Optional[tuple[float, float, float, float]]) -> bool:
    if bbox is None:
        return True
    return bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]


class OSMGeoExtractor(osmium.SimpleHandler):
    """Single-pass pyosmium extractor for address points, streets, and places/estates."""

    def __init__(self, bbox: Optional[tuple[float, float, float, float]] = DUBLIN_BBOX):
        super().__init__()
        self.bbox = bbox
        self.addresses: list[tuple] = []
        self.street_segments: list[tuple] = []
        self.places: list[tuple] = []

    def _record_element(self, tags, lat: float, lon: float, is_way: bool = False):
        if not _in_bbox(lat, lon, self.bbox):
            return

        postcode = tags.get("addr:postcode", "")
        housenum = tags.get("addr:housenumber", "")
        street = tags.get("addr:street", "") or tags.get("addr:place", "")
        housename = tags.get("addr:housename", "")
        suburb = tags.get("addr:suburb", "") or tags.get("addr:city", "")
        name = tags.get("name", "")

        # 1. Address points / buildings
        if postcode or (housenum and street) or (housename and (street or postcode or suburb)):
            ec = normalize_eircode(postcode)
            rk = ec[:3] if ec else ""
            # Also handle partial routing keys like "D04" or "Dublin 4" in addr:postcode
            if not rk and postcode:
                p_clean = normalize_text(postcode).replace(" ", "")
                if len(p_clean) == 3 and p_clean[0].isalpha():
                    rk = p_clean
            self.addresses.append((
                ec,
                rk,
                normalize_house_number(housenum),
                normalize_street(street),
                normalize_text(housename),
                normalize_text(suburb),
                round(lat, 6),
                round(lon, 6),
            ))

        # 2. Named streets (ways with highway tag)
        if is_way and name:
            hw = tags.get("highway", "")
            if hw in _HIGHWAY_TYPES:
                st_norm = normalize_street(name)
                if st_norm:
                    self.street_segments.append((st_norm, round(lat, 6), round(lon, 6)))

        # 3. Places, suburbs, townlands, residential estates, named apartment buildings
        if name:
            place = tags.get("place", "")
            landuse = tags.get("landuse", "")
            building = tags.get("building", "")
            boundary = tags.get("boundary", "")
            kind = ""
            if place in _PLACE_TYPES:
                kind = f"place:{place}"
            elif landuse == "residential":
                kind = "landuse:residential"
            elif building in {"apartments", "residential", "house", "terrace"}:
                kind = f"building:{building}"
            elif boundary == "administrative" and tags.get("admin_level") in {"8", "9", "10"}:
                kind = f"admin:{tags.get('admin_level')}"

            if kind:
                self.places.append((
                    normalize_text(name),
                    normalize_street(name),
                    kind,
                    round(lat, 6),
                    round(lon, 6),
                ))

    def node(self, n):
        if not n.tags or not n.location.valid():
            return
        self._record_element(n.tags, n.location.lat, n.location.lon, is_way=False)

    def way(self, w):
        if not w.tags or len(w.nodes) == 0:
            return
        # Quick tag pre-check before touching node coordinates
        t = w.tags
        has_interest = (
            "addr:postcode" in t
            or "addr:housenumber" in t
            or "addr:housename" in t
            or ("name" in t and (
                "highway" in t
                or "place" in t
                or t.get("landuse") == "residential"
                or t.get("building") in {"apartments", "residential", "house", "terrace"}
                or t.get("boundary") == "administrative"
            ))
        )
        if not has_interest:
            return

        lats = []
        lons = []
        for nd in w.nodes:
            if nd.location.valid():
                lats.append(nd.location.lat)
                lons.append(nd.location.lon)
        if not lats:
            return
        lat = sum(lats) / len(lats)
        lon = sum(lons) / len(lons)
        self._record_element(t, lat, lon, is_way=True)


def _cluster_streets(seg_df: pd.DataFrame, max_dist_km: float = 2.0) -> pd.DataFrame:
    """
    Cluster segments of the same street name that are within `max_dist_km` of each other,
    so duplicate street names in different suburbs (e.g. Main Street in Swords vs Lucan)
    remain separate clusters while segments of the same road merge into one midpoint.
    """
    if seg_df.empty:
        return pd.DataFrame(columns=["street_norm", "lat", "lng", "seg_count"])

    rows = []
    # 1 deg lat ~ 111 km, 1 deg lon ~ 66 km in Ireland
    for street_norm, grp in seg_df.groupby("street_norm", sort=False):
        pts = list(zip(grp["lat"].tolist(), grp["lng"].tolist()))
        clusters: list[list[tuple[float, float]]] = []
        for lat, lon in pts:
            placed = False
            for cl in clusters:
                clat, clon = cl[0]
                dlat = (lat - clat) * 111.0
                dlon = (lon - clon) * 66.0
                if math.hypot(dlat, dlon) <= max_dist_km:
                    cl.append((lat, lon))
                    placed = True
                    break
            if not placed:
                clusters.append([(lat, lon)])

        for cl in clusters:
            mean_lat = sum(p[0] for p in cl) / len(cl)
            mean_lon = sum(p[1] for p in cl) / len(cl)
            rows.append((street_norm, round(mean_lat, 6), round(mean_lon, 6), len(cl)))

    return pd.DataFrame(rows, columns=["street_norm", "lat", "lng", "seg_count"])


def build_osm_index(
    pbf_path: Path = DEFAULT_PBF,
    out_dir: Path = DEFAULT_OUT_DIR,
    dublin_only: bool = True,
) -> Path:
    """Extract OSM addresses, clustered streets, places/estates, and routing key centroids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bbox = DUBLIN_BBOX if dublin_only else None

    print(f"Parsing OSM PBF: {pbf_path} (dublin_only={dublin_only})...")
    handler = OSMGeoExtractor(bbox=bbox)
    fp = (
        osmium.FileProcessor(str(pbf_path))
        .with_locations("sparse_mem_array")
        .with_filter(osmium.filter.EmptyTagFilter())
        .with_filter(
            osmium.filter.KeyFilter(
                "addr:postcode", "addr:housenumber", "addr:housename", "addr:street",
                "highway", "place", "landuse", "building", "boundary",
            )
        )
    )
    for obj in fp:
        if obj.is_node():
            handler.node(obj)
        elif obj.is_way():
            handler.way(obj)

    addr_df = pd.DataFrame(
        handler.addresses,
        columns=[
            "eircode_norm", "routing_key", "house_num_norm", "street_norm",
            "housename_norm", "suburb_norm", "lat", "lng",
        ],
    )
    seg_df = pd.DataFrame(
        handler.street_segments,
        columns=["street_norm", "lat", "lng"],
    )
    places_df = pd.DataFrame(
        handler.places,
        columns=["name_norm", "street_norm", "kind", "lat", "lng"],
    )

    print(f"Extracted {len(addr_df):,} address points, {len(seg_df):,} street segments, {len(places_df):,} places/estates")

    # Cluster street segments to preserve distinct same-name streets across suburbs
    streets_df = _cluster_streets(seg_df, max_dist_km=2.0)

    # Also add streets inferred from address points (in case a street has addr:street points but unnamed highway)
    addr_streets = (
        addr_df[addr_df["street_norm"] != ""]
        .groupby("street_norm")[["lat", "lng"]]
        .median()
        .reset_index()
    )
    addr_streets["seg_count"] = 1
    existing_streets = set(streets_df["street_norm"])
    extra_streets = addr_streets[~addr_streets["street_norm"].isin(existing_streets)]
    if not extra_streets.empty:
        streets_df = pd.concat([streets_df, extra_streets], ignore_index=True)

    # Compute data-driven routing key centroids from OSM postcode points
    rk_df = (
        addr_df[addr_df["routing_key"] != ""]
        .groupby("routing_key")
        .agg(lat=("lat", "median"), lng=("lng", "median"), count=("lat", "size"))
        .reset_index()
    )

    addr_df.to_parquet(out_dir / "addresses.parquet", index=False)
    streets_df.to_parquet(out_dir / "streets.parquet", index=False)
    places_df.to_parquet(out_dir / "places.parquet", index=False)
    rk_df.to_parquet(out_dir / "routing_keys.parquet", index=False)

    print(
        f"Saved OSM index to {out_dir}: "
        f"{len(addr_df):,} addresses, {len(streets_df):,} street clusters, "
        f"{len(places_df):,} places, {len(rk_df):,} routing keys"
    )
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build local OSM geocoding index")
    parser.add_argument("--pbf", type=Path, default=DEFAULT_PBF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--all", action="store_true", help="Extract all of Ireland instead of Dublin bbox")
    args = parser.parse_args()
    build_osm_index(pbf_path=args.pbf, out_dir=args.out_dir, dublin_only=not args.all)
