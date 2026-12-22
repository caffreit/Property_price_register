"""Build county-tagged all-Ireland OSM geocoding tables (including all 26 counties & ~61k townlands)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import osmium
import pandas as pd
import shapely
from shapely.geometry import Point
from shapely.strtree import STRtree

from .normalize import (
    normalize_eircode,
    normalize_house_number,
    normalize_street,
    normalize_text,
)

DEFAULT_PBF = Path(__file__).parent.parent / "geo_cache" / "ireland-latest.osm.pbf"
DEFAULT_OUT_DIR = Path(__file__).parent.parent / "geo_cache" / "osm_ireland"

ROI_COUNTIES = {
    "Carlow", "Cavan", "Clare", "Cork", "Donegal", "Dublin", "Galway",
    "Kerry", "Kildare", "Kilkenny", "Laois", "Leitrim", "Limerick", "Longford",
    "Louth", "Mayo", "Meath", "Monaghan", "Offaly", "Roscommon", "Sligo",
    "Tipperary", "Waterford", "Westmeath", "Wexford", "Wicklow",
}

_PLACE_TYPES = {
    "suburb", "quarter", "neighbourhood", "neighborhood", "village", "town",
    "hamlet", "locality", "city_district", "borough", "isolated_dwelling", "city",
}

_HIGHWAY_TYPES = {
    "residential", "unclassified", "tertiary", "secondary", "primary", "trunk",
    "living_street", "pedestrian", "service", "road", "track",
}


def _canonical_county(name: str) -> str:
    if not name:
        return ""
    s = name.strip()
    if s.lower().startswith("county "):
        s = s[7:].strip()
    if s in ROI_COUNTIES:
        return s
    return ""


def extract_counties_and_townlands(pbf_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract the 26 RoI county polygons (admin_level=6) and all Irish townland centroids (admin_level=10)
    in a single pyosmium area pass.
    """
    t0 = time.time()
    wkbfab = osmium.geom.WKBFactory()
    county_rows = []
    townland_rows = []

    print(f"Pass 1/2: Extracting 26 RoI county polygons & townland centroids from {pbf_path}...")
    fp = (
        osmium.FileProcessor(str(pbf_path))
        .with_areas(
            osmium.filter.TagFilter(("boundary", "administrative"))
        )
    )
    for obj in fp:
        if not obj.is_area():
            continue
        al = obj.tags.get("admin_level", "")
        if al == "6":
            iso = obj.tags.get("ISO3166-2", "")
            cname = _canonical_county(obj.tags.get("name:en", "") or obj.tags.get("name", ""))
            if cname and (iso.startswith("IE-") or not iso):
                try:
                    wkb = wkbfab.create_multipolygon(obj)
                    geom = shapely.from_wkb(wkb)
                    c = geom.centroid
                    # Keep simplified geometry for fast plotting + exact geometry for tagging
                    county_rows.append((cname, wkb, geom.simplify(0.002, preserve_topology=True).wkb, round(c.y, 6), round(c.x, 6)))
                except Exception:
                    pass
        elif al == "10":
            tname = obj.tags.get("name:en", "") or obj.tags.get("name", "")
            if not tname:
                continue
            try:
                wkb = wkbfab.create_multipolygon(obj)
                geom = shapely.from_wkb(wkb)
                c = geom.centroid
                townland_rows.append((
                    normalize_text(tname),
                    normalize_street(tname),
                    "admin:townland",
                    round(c.y, 6),
                    round(c.x, 6),
                ))
            except Exception:
                pass

    counties_df = pd.DataFrame(
        county_rows, columns=["county", "wkb", "wkb_simple", "lat", "lng"]
    ).drop_duplicates(subset=["county"], keep="first").reset_index(drop=True)
    townlands_df = pd.DataFrame(
        townland_rows, columns=["name_norm", "street_norm", "kind", "lat", "lng"]
    )
    print(
        f"Pass 1 complete in {time.time() - t0:.1f}s: "
        f"{len(counties_df)} RoI counties, {len(townlands_df):,} townland centroids"
    )
    return counties_df, townlands_df


def assign_counties(
    lats: np.ndarray,
    lngs: np.ndarray,
    county_names: list[str],
    county_geoms: list,
    buffered_geoms: list,
) -> list[str]:
    """Fast vectorized point-in-polygon county assignment using Shapely STRtree (with coastal buffer fallback)."""
    n = len(lats)
    if n == 0:
        return []
    pts = shapely.points(lngs, lats)
    tree = STRtree(county_geoms)
    # query returns (input_idx, tree_idx) pairs where point is covered by polygon
    in_idx, poly_idx = tree.query(pts, predicate="intersects")
    out = [""] * n
    for i, p in zip(in_idx, poly_idx):
        if not out[i]:
            out[i] = county_names[p]

    # Coastal / island fallback (~2.5 km buffer) for unassigned points
    missing = [i for i, c in enumerate(out) if not c]
    if missing:
        buf_tree = STRtree(buffered_geoms)
        m_pts = pts[missing]
        mi, mp = buf_tree.query(m_pts, predicate="intersects")
        for loc_i, p in zip(mi, mp):
            orig_i = missing[loc_i]
            if not out[orig_i]:
                out[orig_i] = county_names[p]

    return out


def _cluster_streets_by_county(seg_df: pd.DataFrame, max_dist_km: float = 2.0) -> pd.DataFrame:
    """Cluster street segments of the same (county, street_norm) within max_dist_km."""
    if seg_df.empty:
        return pd.DataFrame(columns=["county", "street_norm", "lat", "lng", "seg_count"])

    rows = []
    for (county, street_norm), grp in seg_df.groupby(["county", "street_norm"], sort=False):
        pts = list(zip(grp["lat"].tolist(), grp["lng"].tolist()))
        clusters: list[list[tuple[float, float]]] = []
        for lat, lon in pts:
            placed = False
            for cl in clusters:
                clat, clon = cl[0]
                if math.hypot((lat - clat) * 111.0, (lon - clon) * 66.0) <= max_dist_km:
                    cl.append((lat, lon))
                    placed = True
                    break
            if not placed:
                clusters.append([(lat, lon)])

        for cl in clusters:
            mean_lat = sum(p[0] for p in cl) / len(cl)
            mean_lon = sum(p[1] for p in cl) / len(cl)
            rows.append((county, street_norm, round(mean_lat, 6), round(mean_lon, 6), len(cl)))

    return pd.DataFrame(rows, columns=["county", "street_norm", "lat", "lng", "seg_count"])


def build_all_ireland_osm_index(
    pbf_path: Path = DEFAULT_PBF,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # Pass 1: Counties & Townlands
    counties_df, townlands_df = extract_counties_and_townlands(pbf_path)
    county_names = counties_df["county"].tolist()
    county_geoms = [shapely.from_wkb(w) for w in counties_df["wkb"]]
    buffered_geoms = [g.buffer(0.025) for g in county_geoms]

    # Pass 2: Addresses, Streets, Places/Estates (C++ filtered!)
    t1 = time.time()
    print(f"Pass 2/2: Extracting addresses, streets, and places across Ireland from {pbf_path}...")
    addresses = []
    street_segments = []
    places = []

    fp = (
        osmium.FileProcessor(str(pbf_path))
        .with_locations("sparse_mem_array")
        .with_filter(osmium.filter.EmptyTagFilter())
        .with_filter(
            osmium.filter.KeyFilter(
                "addr:postcode", "addr:housenumber", "addr:housename", "addr:street",
                "highway", "place", "landuse", "building",
            )
        )
    )

    for obj in fp:
        if obj.is_node():
            if not obj.location.valid():
                continue
            lat, lon = obj.location.lat, obj.location.lon
            is_way = False
        elif obj.is_way():
            if len(obj.nodes) == 0:
                continue
            t = obj.tags
            has_interest = (
                "addr:postcode" in t
                or "addr:housenumber" in t
                or "addr:housename" in t
                or ("name" in t and (
                    t.get("highway", "") in _HIGHWAY_TYPES
                    or t.get("place", "") in _PLACE_TYPES
                    or t.get("landuse") == "residential"
                    or t.get("building") in {"apartments", "residential", "house", "terrace"}
                ))
            )
            if not has_interest:
                continue
            lats = [nd.location.lat for nd in obj.nodes if nd.location.valid()]
            lons = [nd.location.lon for nd in obj.nodes if nd.location.valid()]
            if not lats:
                continue
            lat = sum(lats) / len(lats)
            lon = sum(lons) / len(lons)
            is_way = True
        else:
            continue

        # Coarse Republic of Ireland bounding box pre-filter
        if not (51.35 <= lat <= 55.45 and -10.75 <= lon <= -5.90):
            continue

        tags = obj.tags
        postcode = tags.get("addr:postcode", "")
        housenum = tags.get("addr:housenumber", "")
        street = tags.get("addr:street", "") or tags.get("addr:place", "")
        housename = tags.get("addr:housename", "")
        suburb = tags.get("addr:suburb", "") or tags.get("addr:city", "")
        name = tags.get("name:en", "") or tags.get("name", "")

        if postcode or (housenum and street) or (housename and (street or postcode or suburb)):
            ec = normalize_eircode(postcode)
            rk = ec[:3] if ec else ""
            if not rk and postcode:
                p_clean = normalize_text(postcode).replace(" ", "")
                if len(p_clean) == 3 and p_clean[0].isalpha():
                    rk = p_clean
            addresses.append((
                ec, rk, normalize_house_number(housenum),
                normalize_street(street), normalize_text(housename),
                normalize_text(suburb), round(lat, 6), round(lon, 6),
            ))

        if is_way and name and tags.get("highway", "") in _HIGHWAY_TYPES:
            st_norm = normalize_street(name)
            if st_norm:
                street_segments.append((st_norm, round(lat, 6), round(lon, 6)))

        if name:
            place = tags.get("place", "")
            landuse = tags.get("landuse", "")
            building = tags.get("building", "")
            kind = ""
            if place in _PLACE_TYPES:
                kind = f"place:{place}"
            elif landuse == "residential":
                kind = "landuse:residential"
            elif building in {"apartments", "residential", "house", "terrace"}:
                kind = f"building:{building}"
            if kind:
                places.append((normalize_text(name), normalize_street(name), kind, round(lat, 6), round(lon, 6)))

    print(
        f"Pass 2 extraction done in {time.time() - t1:.1f}s: "
        f"{len(addresses):,} addresses, {len(street_segments):,} street segs, {len(places):,} places"
    )

    # Convert to DataFrames and assign exact RoI county (dropping NI points outside RoI)
    t2 = time.time()
    addr_df = pd.DataFrame(
        addresses,
        columns=[
            "eircode_norm", "routing_key", "house_num_norm", "street_norm",
            "housename_norm", "suburb_norm", "lat", "lng",
        ],
    )
    addr_df["county"] = assign_counties(addr_df["lat"].to_numpy(), addr_df["lng"].to_numpy(), county_names, county_geoms, buffered_geoms)
    addr_df = addr_df[addr_df["county"] != ""].reset_index(drop=True)

    seg_df = pd.DataFrame(street_segments, columns=["street_norm", "lat", "lng"])
    seg_df["county"] = assign_counties(seg_df["lat"].to_numpy(), seg_df["lng"].to_numpy(), county_names, county_geoms, buffered_geoms)
    seg_df = seg_df[seg_df["county"] != ""].reset_index(drop=True)
    streets_df = _cluster_streets_by_county(seg_df, max_dist_km=2.0)

    # Supplement streets from address points
    addr_streets = (
        addr_df[addr_df["street_norm"] != ""]
        .groupby(["county", "street_norm"])[["lat", "lng"]]
        .median()
        .reset_index()
    )
    addr_streets["seg_count"] = 1
    existing_keys = set(zip(streets_df["county"], streets_df["street_norm"]))
    extra_mask = [
        (c, s) not in existing_keys for c, s in zip(addr_streets["county"], addr_streets["street_norm"])
    ]
    if any(extra_mask):
        streets_df = pd.concat([streets_df, addr_streets[extra_mask]], ignore_index=True)

    # Combine OSM places/estates + all ~61k townlands
    places_df = pd.DataFrame(places, columns=["name_norm", "street_norm", "kind", "lat", "lng"])
    places_df = pd.concat([places_df, townlands_df], ignore_index=True)
    places_df["county"] = assign_counties(places_df["lat"].to_numpy(), places_df["lng"].to_numpy(), county_names, county_geoms, buffered_geoms)
    places_df = places_df[places_df["county"] != ""].reset_index(drop=True)

    # Data-driven routing key centroids (national + per county)
    rk_df = (
        addr_df[addr_df["routing_key"] != ""]
        .groupby("routing_key")
        .agg(lat=("lat", "median"), lng=("lng", "median"), count=("lat", "size"))
        .reset_index()
    )

    print(f"County assignment & clustering done in {time.time() - t2:.1f}s")

    counties_df.to_parquet(out_dir / "counties.parquet", index=False)
    addr_df.to_parquet(out_dir / "addresses.parquet", index=False)
    streets_df.to_parquet(out_dir / "streets.parquet", index=False)
    places_df.to_parquet(out_dir / "places.parquet", index=False)
    rk_df.to_parquet(out_dir / "routing_keys.parquet", index=False)

    print(
        f"Saved All-Ireland OSM index to {out_dir} in {time.time() - t_start:.1f}s:\n"
        f"  Counties:     {len(counties_df)}\n"
        f"  Addresses:    {len(addr_df):,}\n"
        f"  Streets:      {len(streets_df):,}\n"
        f"  Places+Townl: {len(places_df):,}\n"
        f"  Routing keys: {len(rk_df):,}"
    )
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build all-Ireland county-tagged OSM index")
    parser.add_argument("--pbf", type=Path, default=DEFAULT_PBF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    build_all_ireland_osm_index(pbf_path=args.pbf, out_dir=args.out_dir)
