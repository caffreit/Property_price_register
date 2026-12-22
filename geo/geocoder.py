"""Local hybrid waterfall geocoder combining ECAF (eircodes.csv) + OpenStreetMap indices."""

from __future__ import annotations

import difflib
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd

from .normalize import (
    extract_routing_key,
    normalize_eircode,
    normalize_house_number,
    normalize_street,
    normalize_text,
    parse_ppr_address,
)

# Common trailing street words we can strip as a fallback variant ("OAK PARK AVE" -> "OAK PARK")
_STREET_SUFFIX_RE = re.compile(
    r"\b(?:ROAD|AVENUE|STREET|DRIVE|PARK|LANE|CLOSE|COURT|CRESCENT|GARDENS|GARDEN|"
    r"TERRACE|PLACE|GROVE|SQUARE|VIEW|WALK|WAY|MEWS|HEIGHTS|ROW|RISE|HILL|GREEN|"
    r"VALE|WOOD|WOODS|HALL|MANOR|LODGE|HOUSE|ESTATE|VILLAGE|PARADE|QUAY|LOWER|UPPER|NORTH|SOUTH)\b$"
)

# Priority order for OSM place kinds when picking an anchor or place match
_PLACE_KIND_PRIORITY = {
    "building:apartments": 1,
    "building:residential": 1,
    "landuse:residential": 2,
    "place:neighbourhood": 3,
    "place:neighborhood": 3,
    "place:quarter": 4,
    "place:suburb": 5,
    "place:village": 5,
    "place:town": 5,
    "place:locality": 6,
    "place:hamlet": 6,
    "place:city_district": 7,
    "admin:10": 7,
    "admin:9": 8,
    "admin:8": 8,
}

# Coarse Dublin district fallback centroids for any routing key sparse in OSM
_DUBLIN_DISTRICT_FALLBACK = {
    "D01": (53.3520, -6.2560),
    "D02": (53.3400, -6.2530),
    "D03": (53.3640, -6.2120),
    "D04": (53.3260, -6.2280),
    "D05": (53.3840, -6.1910),
    "D06": (53.3180, -6.2650),
    "D6W": (53.3090, -6.3050),
    "D07": (53.3570, -6.2880),
    "D08": (53.3380, -6.2860),
    "D09": (53.3850, -6.2500),
    "D10": (53.3430, -6.3570),
    "D11": (53.3950, -6.2980),
    "D12": (53.3180, -6.3220),
    "D13": (53.3960, -6.1450),
    "D14": (53.2950, -6.2520),
    "D15": (53.3920, -6.3900),
    "D16": (53.2770, -6.2710),
    "D17": (53.4020, -6.2050),
    "D18": (53.2580, -6.1900),
    "D20": (53.3500, -6.3650),
    "D22": (53.3230, -6.3970),
    "D24": (53.2850, -6.3730),
}


# Generic building/block labels that must NEVER be matched standalone across Dublin
_GENERIC_BUILDING_RE = re.compile(
    r"^(?:BLOCK|PHASE|BUILDING|TOWER|WING|HOUSE|UNIT|APT|APARTMENT|FLAT|FLOOR|LEVEL|NO|NUMBER|SITE|"
    r"THE\s+BLOCK|THE\s+HOUSE|THE\s+COURT|THE\s+LODGE|THE\s+COTTAGE|THE\s+MEWS)\b(?:\s+[A-Z0-9-]+)?$",
    re.IGNORECASE,
)

# Common generic sub-road/estate names repeated across many Dublin estates;
# only accept them when tightly anchored to the right suburb/district
_AMBIGUOUS_SUBROADS = {
    "THE AVENUE", "THE WALK", "THE VIEW", "THE GROVE", "THE PARK", "THE GREEN",
    "THE MEADOW", "THE MEADOWS", "THE HEIGHTS", "THE DRIVE", "THE RISE", "THE LAWN",
    "THE LAWNS", "THE CLOSE", "THE COURT", "THE COURTYARD", "THE MEWS", "THE COPSE",
    "THE DALE", "THE VALE", "THE CRESCENT", "THE GARDENS", "THE GARDEN", "THE OAKS",
    "THE OAK", "THE ELM", "THE ELMS", "THE WILLOW", "THE WILLOWS", "THE BIRCHES",
    "THE PINES", "THE CEDARS", "THE MAPLES", "THE ASH", "THE BEECHES", "THE SYCAMORES",
    "THE CHESTNUTS", "THE LARCHES", "THE ROWANS", "THE ORCHARD", "THE SQUARE",
    "THE TERRACE", "THE WOODS", "THE WOOD", "THE GLADE", "THE HEATH", "THE GRANGE",
    "MAIN STREET", "CHURCH ROAD", "STATION ROAD", "NEW STREET", "HIGH STREET",
    "MILL ROAD", "CHAPEL LANE", "OLD ROAD", "SEA ROAD", "BEACH ROAD", "COAST ROAD",
}

# Stripped street cores too generic for fuzzy suffix-stripping
_GENERIC_CORES = {
    "PARK", "GARDEN", "GARDENS", "COURT", "GREEN", "HILL", "VIEW", "MAIN", "NEW", "OLD",
    "NORTH", "SOUTH", "EAST", "WEST", "UPPER", "LOWER", "CHURCH", "STATION", "BRIDGE",
    "CASTLE", "MILL", "ROAD", "STREET", "AVENUE", "DRIVE", "LANE", "CLOSE", "PLACE",
    "GROVE", "SQUARE", "HOUSE", "LODGE", "BLOCK", "THE", "SAINT", "MOUNT", "WOOD",
}


def _is_specific_building(name: str) -> bool:
    if not name or len(name) < 4:
        return False
    return not bool(_GENERIC_BUILDING_RE.fullmatch(name.strip()))


def _is_generic_label(name: str) -> bool:
    """True for junk/block-only labels like 'BLOCK A', 'BLOCK 6', 'PHASE 2'."""
    if not name or len(name) < 3:
        return True
    return bool(_GENERIC_BUILDING_RE.fullmatch(name.strip()))


_WIDE_DUBLIN_DISTRICTS = {"D13", "D15", "D16", "D18", "D22", "D24"}


def _rk_max_radius_km(routing_key: str, county: str = "Dublin") -> float:
    """Dublin city districts are compact; rural routing keys (e.g. H91 Galway, F92 Donegal) span wider areas."""
    if county.lower() == "dublin":
        if routing_key in _WIDE_DUBLIN_DISTRICTS:
            return 8.5
        if routing_key and routing_key.startswith("D"):
            return 5.5
        return 11.5
    # Non-Dublin counties are already county-scoped; allow generous rural routing-key spread
    return 40.0


def _dist_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Fast local Euclidean approximation in km (accurate across Ireland)."""
    return math.hypot((lat1 - lat2) * 111.0, (lng1 - lng2) * 66.0)


def _strip_suffix(street_norm: str) -> str:
    s = _STREET_SUFFIX_RE.sub("", street_norm).strip()
    if len(s) < 5 or s in _GENERIC_CORES:
        return ""
    return s


def _parse_int_prefix(house_num: str) -> Optional[int]:
    m = re.match(r"^(\d+)", house_num or "")
    return int(m.group(1)) if m else None


class HybridLocalGeocoder:
    """
    Hybrid local geocoder using:
      1) ECAF structured address enrichment (from eircodes.csv index)
      2) Local OSM spatial index (addresses, streets, places/estates, routing keys)
    """

    def __init__(
        self,
        ecaf_parquet: Optional[Path] = None,
        osm_dir: Optional[Path] = None,
        *,
        ecaf_df: Optional[pd.DataFrame] = None,
        addr_df: Optional[pd.DataFrame] = None,
        streets_df: Optional[pd.DataFrame] = None,
        places_df: Optional[pd.DataFrame] = None,
        rk_df: Optional[pd.DataFrame] = None,
        county_name: str = "Dublin",
        verbose: bool = True,
    ):
        self.county_name = county_name
        self.ecaf_by_code: dict[str, tuple] = {}
        self.eircode_coords: dict[str, tuple[float, float]] = {}
        self.addr_by_street_num: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        self.addr_by_street: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        self.addr_by_housename: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self.streets: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self.streets_core: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        self.street_grid: dict[tuple[int, int], list[tuple[str, float, float]]] = defaultdict(list)
        self.places: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        self.places_street_norm: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        self.townlands: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self.routing_keys: dict[str, tuple[float, float]] = dict(_DUBLIN_DISTRICT_FALLBACK) if county_name.lower() == "dublin" else {}
        self._all_street_names: list[str] = []

        if ecaf_df is not None:
            self._ingest_ecaf_df(ecaf_df, verbose=verbose)
        elif ecaf_parquet is not None:
            self._load_ecaf(ecaf_parquet, verbose=verbose)

        if addr_df is not None and streets_df is not None and places_df is not None and rk_df is not None:
            self._ingest_osm_dfs(addr_df, streets_df, places_df, rk_df, verbose=verbose)
        elif osm_dir is not None:
            self._load_osm(osm_dir, verbose=verbose)

    def _ingest_ecaf_df(self, df: pd.DataFrame, verbose: bool = True):
        for row in df.itertuples(index=False):
            ec = row.eircode_norm
            if ec:
                self.ecaf_by_code[ec] = row
        if verbose:
            print(f"Loaded {len(self.ecaf_by_code):,} ECAF records")

    def _load_ecaf(self, ecaf_parquet: Path, verbose: bool = True):
        if not ecaf_parquet.exists():
            if verbose:
                print(f"Warning: ECAF index not found at {ecaf_parquet}; running without ECAF enrichment.")
            return
        df = pd.read_parquet(
            ecaf_parquet,
            columns=[
                "eircode_norm", "routing_key", "house_num_norm", "street_norm",
                "street2_norm", "group_norm", "building_norm",
                "loc1_norm", "loc2_norm", "loc3_norm",
                "BUILDING_NUMBER", "BUILDING_GROUP_NAME", "PRIMARY_THOROUGHFARE", "PRIMARY_LOCALITY",
            ],
        )
        self._ingest_ecaf_df(df, verbose=verbose)

    def _load_osm(self, osm_dir: Path, verbose: bool = True):
        rk_df = pd.read_parquet(osm_dir / "routing_keys.parquet")
        addr_df = pd.read_parquet(osm_dir / "addresses.parquet")
        st_df = pd.read_parquet(osm_dir / "streets.parquet")
        pl_df = pd.read_parquet(osm_dir / "places.parquet")
        self._ingest_osm_dfs(addr_df, st_df, pl_df, rk_df, verbose=verbose)

    def _ingest_osm_dfs(
        self,
        addr_df: pd.DataFrame,
        st_df: pd.DataFrame,
        pl_df: pd.DataFrame,
        rk_df: pd.DataFrame,
        verbose: bool = True,
    ):
        # 1. Routing keys (data-driven centroids from OSM postcodes)
        for row in rk_df.itertuples(index=False):
            if row.count >= 3:
                self.routing_keys[row.routing_key] = (float(row.lat), float(row.lng))

        # 2. Addresses (rooftop Eircodes, house_num + street, housenames)
        for row in addr_df.itertuples(index=False):
            lat, lng = float(row.lat), float(row.lng)
            if row.eircode_norm and row.eircode_norm not in self.eircode_coords:
                self.eircode_coords[row.eircode_norm] = (lat, lng)
            if row.street_norm:
                if row.house_num_norm:
                    self.addr_by_street_num[(row.street_norm, row.house_num_norm)].append((lat, lng))
                    self.addr_by_street[row.street_norm].append((row.house_num_norm, lat, lng))
            if row.housename_norm and len(row.housename_norm) >= 4:
                self.addr_by_housename[row.housename_norm].append((lat, lng))

        # 3. Streets (clustered segments)
        for row in st_df.itertuples(index=False):
            st = row.street_norm
            lat, lng = float(row.lat), float(row.lng)
            self.streets[st].append((lat, lng))
            gx, gy = int(lat / 0.05), int(lng / 0.05)
            self.street_grid[(gx, gy)].append((st, lat, lng))
            core = _strip_suffix(st)
            if core and core != st:
                self.streets_core[core].append((st, lat, lng))

        self._all_street_names = list(self.streets.keys())

        # 4. Places, estates, apartment buildings, suburbs, townlands
        for row in pl_df.itertuples(index=False):
            lat, lng = float(row.lat), float(row.lng)
            if row.kind == "admin:townland":
                if row.name_norm:
                    self.townlands[row.name_norm].append((lat, lng))
            else:
                if row.name_norm:
                    self.places[row.name_norm].append((row.kind, lat, lng))
                if row.street_norm and row.street_norm != row.name_norm:
                    self.places_street_norm[row.street_norm].append((row.kind, lat, lng))

        if verbose:
            print(
                f"Loaded OSM index ({self.county_name}): {len(self.eircode_coords):,} Eircodes, "
                f"{len(self.addr_by_street_num):,} house+street pts, "
                f"{len(self.streets):,} streets, "
                f"{len(self.places):,} places, {len(self.townlands):,} townlands, "
                f"{len(self.routing_keys):,} routing keys"
            )

    def _pick_best(
        self,
        candidates: list[tuple[float, float]],
        anchor: Optional[tuple[float, float]],
        max_dist_km: float,
        rk_anchor: Optional[tuple[float, float]] = None,
        rk_max_km: float = 11.5,
        require_anchor: bool = False,
    ) -> Optional[tuple[float, float]]:
        """Select closest candidate to anchor, also enforcing routing-key bounding radius."""
        if not candidates:
            return None

        # Pre-filter by routing key radius whenever we know the routing key
        pool = candidates
        if rk_anchor is not None:
            pool = [c for c in candidates if _dist_km(rk_anchor[0], rk_anchor[1], c[0], c[1]) <= rk_max_km]
            if not pool:
                return None

        if anchor is None:
            if require_anchor:
                return None
            if len(pool) == 1:
                return pool[0]
            base = pool[0]
            if all(_dist_km(base[0], base[1], c[0], c[1]) <= 3.0 for c in pool[1:]):
                return base
            return None

        best = min(pool, key=lambda c: _dist_km(anchor[0], anchor[1], c[0], c[1]))
        if _dist_km(anchor[0], anchor[1], best[0], best[1]) <= max_dist_km:
            return best
        return None

    def _get_anchor(self, routing_key: str, localities: list[str], county: str = "Dublin") -> tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]:
        """Return (best_anchor, rk_anchor). Locality anchor is constrained tightly around rk_anchor."""
        rk_anchor = self.routing_keys.get(routing_key)
        if county.lower() == "dublin":
            rk_limit = 4.5 if (routing_key and routing_key.startswith("D")) else 9.0
        else:
            rk_limit = 35.0

        # Prefer broad known suburbs/towns/villages/cities first
        for loc in localities:
            if not loc or loc.startswith("DUBLIN "):
                continue
            pts = self.places.get(loc)
            if not pts:
                continue
            place_pts = [
                (lat, lng) for kind, lat, lng in pts
                if kind in {"place:city", "place:town", "place:suburb", "place:village", "place:quarter", "place:neighbourhood", "place:locality", "place:hamlet"}
            ]
            if not place_pts:
                continue
            picked = self._pick_best(place_pts, rk_anchor, max_dist_km=rk_limit, rk_anchor=rk_anchor, rk_max_km=rk_limit)
            if picked is not None:
                return picked, rk_anchor

        # Fallback: unambiguous townland as anchor if no town/suburb matched
        for loc in localities:
            if not loc or len(loc) < 4:
                continue
            tpts = self.townlands.get(loc)
            if tpts:
                picked = self._pick_best(tpts, rk_anchor, max_dist_km=rk_limit, rk_anchor=rk_anchor, rk_max_km=rk_limit)
                if picked is not None:
                    return picked, rk_anchor

        return rk_anchor, rk_anchor

    def geocode_one(self, address: str, county: str, eircode: str) -> dict:
        """Geocode a single (address, county, eircode) tuple down the precision waterfall."""
        ec = normalize_eircode(eircode)
        rk = extract_routing_key(ec, address if county.lower() == "dublin" else None)

        # Stage 0: ECAF enrichment + raw PPR parsing
        ecaf = self.ecaf_by_code.get(ec) if ec else None
        parsed = parse_ppr_address(address, county=county)

        if not rk and parsed["dublin_district"]:
            rk = parsed["dublin_district"]

        numbered_streets: list[tuple[str, str]] = []  # (street_norm, house_num) pairs with strict ownership
        street_candidates: list[str] = []
        building_candidates: list[str] = []
        locality_candidates: list[str] = []
        canonical_addr = ""

        if ecaf is not None:
            if not rk and ecaf.routing_key:
                rk = ecaf.routing_key
            # Strict house_number ownership:
            # - Only pair BUILDING_NUMBER with BUILDING_GROUP_NAME (if present), else PRIMARY_THOROUGHFARE.
            # - Never steal an apartment number from raw PPR when BUILDING_NUMBER is empty!
            if ecaf.house_num_norm:
                if ecaf.group_norm and not _is_generic_label(ecaf.group_norm):
                    numbered_streets.append((ecaf.group_norm, ecaf.house_num_norm))
                elif ecaf.street_norm and not _is_generic_label(ecaf.street_norm):
                    numbered_streets.append((ecaf.street_norm, ecaf.house_num_norm))

            # Most specific complex/estate first, then primary thoroughfare, then secondary thoroughfare
            for s in (ecaf.group_norm, ecaf.street_norm, ecaf.street2_norm):
                if s and not _is_generic_label(s) and s not in street_candidates:
                    street_candidates.append(s)
            for b in (ecaf.building_norm, ecaf.group_norm):
                if _is_specific_building(b) and b not in building_candidates:
                    building_candidates.append(b)
            for loc in (ecaf.loc3_norm, ecaf.loc2_norm, ecaf.loc1_norm):
                if loc and loc not in locality_candidates:
                    locality_candidates.append(loc)
            parts = [p for p in (ecaf.BUILDING_NUMBER, ecaf.BUILDING_GROUP_NAME if hasattr(ecaf, "BUILDING_GROUP_NAME") else "", ecaf.PRIMARY_THOROUGHFARE, ecaf.PRIMARY_LOCALITY) if p]
            canonical_addr = ", ".join(parts)
        else:
            # Without ECAF, only pair the parsed house number with the exact segment it came from
            if parsed["house_number"] and parsed["numbered_street"] and not _is_generic_label(parsed["numbered_street"]):
                numbered_streets.append((parsed["numbered_street"], parsed["house_number"]))

        # Append parsed PPR fields as fallbacks (filtering out generic "BLOCK A" etc.)
        for s in parsed["street_candidates"]:
            if not _is_generic_label(s) and s not in street_candidates:
                street_candidates.append(s)
        for loc in parsed["locality_candidates"]:
            if loc not in locality_candidates:
                locality_candidates.append(loc)

        # Put specific street names ahead of ambiguous sub-road names like "THE WALK" / "THE VIEW"
        specific_streets = [s for s in street_candidates if s not in _AMBIGUOUS_SUBROADS]
        ambiguous_streets = [s for s in street_candidates if s in _AMBIGUOUS_SUBROADS]
        ordered_streets = specific_streets + ambiguous_streets

        anchor, rk_anchor = self._get_anchor(rk, locality_candidates, county=county)
        rk_max_km = _rk_max_radius_km(rk, county=county)

        base_result = {
            "ecaf_matched": ecaf is not None,
            "routing_key": rk,
            "canonical_address": canonical_addr,
        }

        # Tier 1: Exact Eircode in OSM (rooftop)
        if ec and ec in self.eircode_coords:
            lat, lng = self.eircode_coords[ec]
            return {
                **base_result,
                "lat": lat,
                "lng": lng,
                "geo_precision": "rooftop_eircode",
                "geo_source": "osm_eircode",
                "matched_label": ec,
            }

        # Tier 2: Exact house_number + its owning street in OSM (rooftop)
        for st, house_num in numbered_streets:
            pts = self.addr_by_street_num.get((st, house_num))
            if pts:
                is_amb = st in _AMBIGUOUS_SUBROADS
                picked = self._pick_best(
                    pts,
                    anchor,
                    max_dist_km=2.5 if is_amb else 7.0,
                    rk_anchor=rk_anchor,
                    rk_max_km=rk_max_km,
                    require_anchor=is_amb,
                )
                if picked is not None:
                    return {
                        **base_result,
                        "lat": picked[0],
                        "lng": picked[1],
                        "geo_precision": "rooftop_address",
                        "geo_source": "osm_ecaf" if ecaf is not None else "osm_ppr",
                        "matched_label": f"{house_num} {st}",
                    }

        # Tier 3: Nearest numbered neighbor on the SAME owning street in OSM
        for st, house_num in numbered_streets:
            target_int = _parse_int_prefix(house_num)
            if target_int is None:
                continue
            neighbors = self.addr_by_street.get(st)
            if not neighbors:
                continue
            is_amb = st in _AMBIGUOUS_SUBROADS
            dist_limit = 2.5 if is_amb else 6.0
            if anchor is not None:
                valid = [
                    (num, lat, lng)
                    for num, lat, lng in neighbors
                    if _dist_km(anchor[0], anchor[1], lat, lng) <= dist_limit
                    and (rk_anchor is None or _dist_km(rk_anchor[0], rk_anchor[1], lat, lng) <= rk_max_km)
                ]
            elif not is_amb:
                lat0, lng0 = neighbors[0][1], neighbors[0][2]
                valid = neighbors if all(_dist_km(lat0, lng0, x[1], x[2]) <= 3.0 for x in neighbors) else []
            else:
                valid = []

            if valid:
                scored = []
                for num, lat, lng in valid:
                    n_int = _parse_int_prefix(num)
                    if n_int is not None:
                        scored.append((abs(n_int - target_int), lat, lng, num))
                if scored:
                    scored.sort(key=lambda x: x[0])
                    diff, lat, lng, matched_num = scored[0]
                    if diff <= 40:
                        return {
                            **base_result,
                            "lat": lat,
                            "lng": lng,
                            "geo_precision": "street_interpolated",
                            "geo_source": "osm_ecaf" if ecaf is not None else "osm_ppr",
                            "matched_label": f"~{matched_num} {st} (wanted {house_num})",
                        }

        # Tier 4: Exact named building / apartment complex / residential estate in OSM
        # Checked BEFORE parent roads so e.g. "LYNTON COURT" beats generic "MERRION ROAD"
        for bname in building_candidates:
            is_amb = bname in _AMBIGUOUS_SUBROADS
            pts = self.addr_by_housename.get(bname)
            if pts:
                picked = self._pick_best(
                    pts, anchor, max_dist_km=2.5 if is_amb else 5.0,
                    rk_anchor=rk_anchor, rk_max_km=rk_max_km, require_anchor=is_amb,
                )
                if picked is not None:
                    return {
                        **base_result,
                        "lat": picked[0],
                        "lng": picked[1],
                        "geo_precision": "rooftop_building",
                        "geo_source": "osm_building",
                        "matched_label": bname,
                    }
            for lookup in (self.places, self.places_street_norm):
                pts_typed = lookup.get(bname)
                if not pts_typed:
                    continue
                bldg_pts = [
                    (lat, lng)
                    for kind, lat, lng in pts_typed
                    if kind in {"building:apartments", "building:residential", "building:house", "building:terrace", "landuse:residential"}
                ]
                if bldg_pts:
                    picked = self._pick_best(
                        bldg_pts, anchor, max_dist_km=2.5 if is_amb else 5.0,
                        rk_anchor=rk_anchor, rk_max_km=rk_max_km, require_anchor=is_amb,
                    )
                    if picked is not None:
                        return {
                            **base_result,
                            "lat": picked[0],
                            "lng": picked[1],
                            "geo_precision": "rooftop_building",
                            "geo_source": "osm_building_place",
                            "matched_label": bname,
                        }

        # Tier 5: Exact street match in OSM (specific streets checked before ambiguous sub-roads)
        for st in ordered_streets:
            pts = self.streets.get(st)
            if pts:
                is_amb = st in _AMBIGUOUS_SUBROADS
                picked = self._pick_best(
                    pts,
                    anchor,
                    max_dist_km=2.5 if is_amb else 6.0,
                    rk_anchor=rk_anchor,
                    rk_max_km=rk_max_km,
                    require_anchor=is_amb,
                )
                if picked is not None:
                    return {
                        **base_result,
                        "lat": picked[0],
                        "lng": picked[1],
                        "geo_precision": "street_exact",
                        "geo_source": "osm_ecaf" if ecaf is not None else "osm_ppr",
                        "matched_label": st,
                    }

        # Tier 6: Estate / residential complex / neighbourhood in OSM places
        # Strictly exclude town/suburb/village/admin polygons here (those belong in Tier 8)
        _ESTATE_KINDS = {
            "building:apartments", "building:residential", "building:house", "building:terrace",
            "landuse:residential", "place:neighbourhood", "place:neighborhood", "place:quarter",
        }
        for cand in building_candidates + ordered_streets:
            is_amb = cand in _AMBIGUOUS_SUBROADS
            for lookup in (self.places, self.places_street_norm):
                pts_typed = lookup.get(cand)
                if not pts_typed:
                    continue
                estate_pts = [
                    (kind, lat, lng) for kind, lat, lng in pts_typed if kind in _ESTATE_KINDS
                ]
                if not estate_pts:
                    continue
                estate_pts.sort(key=lambda x: _PLACE_KIND_PRIORITY.get(x[0], 99))
                picked = self._pick_best(
                    [(lat, lng) for _, lat, lng in estate_pts],
                    anchor,
                    max_dist_km=2.5 if is_amb else 6.0,
                    rk_anchor=rk_anchor,
                    rk_max_km=rk_max_km,
                    require_anchor=is_amb,
                )
                if picked is not None:
                    return {
                        **base_result,
                        "lat": picked[0],
                        "lng": picked[1],
                        "geo_precision": "estate_or_place",
                        "geo_source": "osm_place",
                        "matched_label": cand,
                    }

        # Tier 7: Street suffix-stripped / close-spell match (strictly within 4.5 km of anchor & inside rk radius)
        if anchor is not None:
            for st in specific_streets:
                core = _strip_suffix(st) or (st if len(st) >= 5 and st not in _GENERIC_CORES else "")
                if core and core in self.streets_core:
                    cands = [
                        (sname, lat, lng)
                        for sname, lat, lng in self.streets_core[core]
                        if _dist_km(anchor[0], anchor[1], lat, lng) <= 4.5
                        and (rk_anchor is None or _dist_km(rk_anchor[0], rk_anchor[1], lat, lng) <= rk_max_km)
                    ]
                    if cands:
                        cands.sort(key=lambda x: _dist_km(anchor[0], anchor[1], x[1], x[2]))
                        return {
                            **base_result,
                            "lat": cands[0][1],
                            "lng": cands[0][2],
                            "geo_precision": "street_fuzzy",
                            "geo_source": "osm_street_core",
                            "matched_label": cands[0][0],
                        }

            # 7b. Typo/close string match restricted to nearby streets via spatial grid
            agx, agy = int(anchor[0] / 0.05), int(anchor[1] / 0.05)
            nearby_streets = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for sname, lat, lng in self.street_grid.get((agx + dx, agy + dy), ()):
                        if _dist_km(anchor[0], anchor[1], lat, lng) <= 4.0 and (
                            rk_anchor is None or _dist_km(rk_anchor[0], rk_anchor[1], lat, lng) <= rk_max_km
                        ):
                            nearby_streets.append((sname, lat, lng))
            if nearby_streets:
                nearby_map: dict[str, tuple[float, float]] = {}
                for sname, lat, lng in nearby_streets:
                    if sname not in nearby_map:
                        nearby_map[sname] = (lat, lng)
                nearby_names = list(nearby_map.keys())
                for st in specific_streets:
                    if len(st) < 5:
                        continue
                    matches = difflib.get_close_matches(st, nearby_names, n=1, cutoff=0.86)
                    if matches:
                        mname = matches[0]
                        lat, lng = nearby_map[mname]
                        return {
                            **base_result,
                            "lat": lat,
                            "lng": lng,
                            "geo_precision": "street_fuzzy",
                            "geo_source": "osm_fuzzy_local",
                            "matched_label": mname,
                        }

        # Tier 7c: Exact Irish Townland match (vital for rural Ireland — ~1-2 km resolution!)
        # Try most specific segments first (street_candidates + locality_candidates)
        if self.townlands:
            tl_max_km = 10.0 if county.lower() == "dublin" else 22.0
            for cand in specific_streets + locality_candidates:
                if not cand or len(cand) < 4 or cand.startswith("DUBLIN "):
                    continue
                tpts = self.townlands.get(cand)
                if not tpts:
                    continue
                picked = self._pick_best(
                    tpts, anchor, max_dist_km=tl_max_km,
                    rk_anchor=rk_anchor, rk_max_km=rk_max_km,
                )
                if picked is not None:
                    return {
                        **base_result,
                        "lat": picked[0],
                        "lng": picked[1],
                        "geo_precision": "townland_centroid",
                        "geo_source": "osm_townland",
                        "matched_label": cand,
                    }

        # Tier 8: Suburb / Town / Village / Locality centroid
        loc_max_km = 9.0 if county.lower() == "dublin" else 28.0
        for loc in locality_candidates:
            if not loc or loc.startswith("DUBLIN ") or len(loc) < 4:
                continue
            pts_typed = self.places.get(loc)
            if pts_typed:
                loc_pts = [
                    (lat, lng)
                    for kind, lat, lng in pts_typed
                    if kind.startswith("place:") or kind.startswith("admin:")
                ]
                pool = loc_pts if loc_pts else [(lat, lng) for _, lat, lng in pts_typed]
                picked = self._pick_best(pool, anchor, max_dist_km=loc_max_km, rk_anchor=rk_anchor, rk_max_km=rk_max_km)
                if picked is not None:
                    return {
                        **base_result,
                        "lat": picked[0],
                        "lng": picked[1],
                        "geo_precision": "locality_centroid",
                        "geo_source": "osm_locality",
                        "matched_label": loc,
                    }

        # Tier 9: Routing key / Dublin postal district centroid
        if rk and rk in self.routing_keys:
            lat, lng = self.routing_keys[rk]
            return {
                **base_result,
                "lat": lat,
                "lng": lng,
                "geo_precision": "routing_key_centroid",
                "geo_source": "osm_routing_key",
                "matched_label": rk,
            }

        # Tier 10: Honestly unmatched (do NOT fake a random county dot)
        return {
            **base_result,
            "lat": None,
            "lng": None,
            "geo_precision": "unmatched",
            "geo_source": "none",
            "matched_label": "",
        }

    def geocode_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate on (Address, County, Eircode), geocode unique rows, and merge back."""
        work = df.copy()
        work["geo_addr_key"] = work["Address"].fillna("").astype(str).str.strip()
        work["geo_county_key"] = work["County"].fillna("").astype(str).str.strip()
        work["geo_eircode_key"] = work["Eircode"].fillna("").astype(str).str.strip()

        unique_df = work[["geo_addr_key", "geo_county_key", "geo_eircode_key"]].drop_duplicates().reset_index(drop=True)
        print(f"Deduplicated {len(work):,} sales -> {len(unique_df):,} unique (Address, County, Eircode) keys")

        results = [
            self.geocode_one(row.geo_addr_key, row.geo_county_key, row.geo_eircode_key)
            for row in unique_df.itertuples(index=False)
        ]
        res_df = pd.concat([unique_df, pd.DataFrame(results)], axis=1)

        merged = work.merge(res_df, on=["geo_addr_key", "geo_county_key", "geo_eircode_key"], how="left")
        merged = merged.drop(columns=["geo_addr_key", "geo_county_key", "geo_eircode_key"])
        return merged
