"""Irish address, street, and Eircode normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

# Dublin postal district pattern (e.g., "Dublin 6W", "Dublin 14", "D6W", "D14")
_DUBLIN_DISTRICT_RE = re.compile(
    r"\b(?:DUBLIN\s*(6W|[1-9]|1[0-9]|2[0-4])|D0?(6W|[1-9]|1[0-9]|2[0-4]))\b",
    re.IGNORECASE,
)

# Eircode pattern (7 chars: routing key + 4 char unique id)
_EIRCODE_RE = re.compile(r"\b([ACDEFHKNPRTVWXY]\d{2}|D6W)\s*([ACDEFHKNPRTVWXY0-9]{4})\b", re.IGNORECASE)

# Trailing street-type abbreviations (only expanded when not at start, or always safe)
_STREET_ABBREV = {
    "RD": "ROAD",
    "AVE": "AVENUE",
    "AV": "AVENUE",
    "PK": "PARK",
    "PRK": "PARK",
    "DR": "DRIVE",
    "DRV": "DRIVE",
    "SQ": "SQUARE",
    "CRES": "CRESCENT",
    "CRESNT": "CRESCENT",
    "CR": "CRESCENT",
    "GDNS": "GARDENS",
    "GDS": "GARDENS",
    "GDN": "GARDEN",
    "TCE": "TERRACE",
    "TER": "TERRACE",
    "TERR": "TERRACE",
    "CT": "COURT",
    "CRT": "COURT",
    "CL": "CLOSE",
    "LN": "LANE",
    "PL": "PLACE",
    "GR": "GROVE",
    "GRV": "GROVE",
    "VW": "VIEW",
    "MT": "MOUNT",
    "UPR": "UPPER",
    "LWR": "LOWER",
    "NTH": "NORTH",
    "STH": "SOUTH",
    "EST": "ESTATE",
    "HTS": "HEIGHTS",
    "HS": "HOUSE",
    "HSE": "HOUSE",
    "BLVD": "BOULEVARD",
    "WK": "WALK",
    "WY": "WAY",
    "MWS": "MEWS",
    "VLG": "VILLAGE",
    "VILL": "VILLAGE",
    "PAR": "PARADE",
    "PDE": "PARADE",
    "STR": "STREET",
}

# Leading prefixes to strip when extracting house/building number
_UNIT_PREFIX_RE = re.compile(
    r"^(?:APT\.?|APARTMENT|FLAT|UNIT|NO\.?|NUMBER|HOUSE|HSE\.?|SITE|BLOCK\s+[A-Z0-9]+)\s+",
    re.IGNORECASE,
)

# Leading house number or number range ("12", "12A", "36-37", "36 37")
_HOUSE_NUM_RE = re.compile(r"^(\d+[A-Z]?(?:\s*[-/]\s*\d+[A-Z]?|\s+\d+[A-Z]?)?)\b[,\s]*(.*)$")

# Trailing Dublin district / county / folio noise inside a comma segment
_TRAILING_NOISE_RE = re.compile(
    r"\b(?:CO\.?\s*[A-Z]+|COUNTY\s+[A-Z]+|DUBLIN\s*(?:6W|[1-9]|1[0-9]|2[0-4])|D0?(?:6W|[1-9]|1[0-9]|2[0-4])|[A-Z]{2}\d{4,}\w*(?:\s*\([^)]*\))?|\(PART OF\))\s*$",
    re.IGNORECASE,
)

_IRISH_COUNTY_NAMES = {
    "CARLOW", "CAVAN", "CLARE", "CORK", "DONEGAL", "DUBLIN", "GALWAY",
    "KERRY", "KILDARE", "KILKENNY", "LAOIS", "LEITRIM", "LIMERICK", "LONGFORD",
    "LOUTH", "MAYO", "MEATH", "MONAGHAN", "OFFALY", "ROSCOMMON", "SLIGO",
    "TIPPERARY", "WATERFORD", "WESTMEATH", "WEXFORD", "WICKLOW",
}


def strip_accents(text: str) -> str:
    """Fold Unicode accents (fadas) to ASCII."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def normalize_eircode(eircode: Optional[str]) -> str:
    """Normalize an Eircode to 7 uppercase alphanumeric chars (no space), or ''."""
    if not eircode or not isinstance(eircode, str):
        return ""
    cleaned = re.sub(r"\s+", "", eircode).upper().strip()
    if len(cleaned) == 7 and cleaned[0].isalpha():
        return cleaned
    return ""


def extract_routing_key(eircode: Optional[str], address: Optional[str] = None) -> str:
    """Return 3-char Eircode routing key from Eircode or inferred from Dublin postal district."""
    ec = normalize_eircode(eircode)
    if ec:
        return ec[:3]
    if address and isinstance(address, str):
        m = _EIRCODE_RE.search(address)
        if m:
            return m.group(1).upper()
        d = extract_dublin_district(address)
        if d:
            return d
    return ""


def extract_dublin_district(text: Optional[str]) -> str:
    """Extract canonical Dublin routing key like 'D04', 'D6W', 'D14' from text."""
    if not text or not isinstance(text, str):
        return ""
    m = _DUBLIN_DISTRICT_RE.search(text)
    if not m:
        return ""
    num = (m.group(1) or m.group(2)).upper()
    if num == "6W":
        return "D6W"
    return f"D{int(num):02d}"


def normalize_text(text: Optional[str]) -> str:
    """Basic uppercase ASCII normalization for matching."""
    if not text or not isinstance(text, str):
        return ""
    s = strip_accents(text).upper()
    s = s.replace("&", " AND ")
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_street(text: Optional[str]) -> str:
    """Normalize an Irish street/thoroughfare name with standard abbreviation expansion."""
    s = normalize_text(text)
    if not s:
        return ""
    tokens = s.split()
    out: list[str] = []
    for i, tok in enumerate(tokens):
        # "ST" at the start (e.g. "ST PATRICKS RD") is SAINT; at the end (e.g. "GRAFTON ST") is STREET
        if tok == "ST":
            if i == 0 or (i < len(tokens) - 1 and tokens[i + 1] not in {"UPPER", "LOWER", "NORTH", "SOUTH", "UPR", "LWR", "NTH", "STH"}):
                out.append("SAINT")
            else:
                out.append("STREET")
        elif tok == "STS":
            out.append("SAINTS")
        elif tok in _STREET_ABBREV:
            out.append(_STREET_ABBREV[tok])
        else:
            out.append(tok)
    return " ".join(out)


def normalize_house_number(val: Optional[str]) -> str:
    """Normalize house number like '12A' or '04' -> '4'."""
    if not val or not isinstance(val, str):
        return ""
    s = normalize_text(val).replace(" ", "")
    # Strip leading zeros on pure numeric prefix
    m = re.match(r"^0*(\d+[A-Z]?)$", s)
    return m.group(1) if m else s


def parse_ppr_address(address: str, county: str = "") -> dict:
    """
    Parse a raw comma-separated PPR address string into candidate parts.

    Returns dict with keys:
      house_number: str (best guess)
      numbered_street: str (street owning house_number)
      parts: list[str] (cleaned comma-separated segments)
      street_candidates: list[str] (normalized street candidates)
      locality_candidates: list[str] (normalized locality/suburb candidates)
      dublin_district: str (e.g. 'D14' or '')
    """
    if not address or not isinstance(address, str):
        return {
            "house_number": "",
            "numbered_street": "",
            "parts": [],
            "street_candidates": [],
            "locality_candidates": [],
            "dublin_district": "",
        }

    county_upper = normalize_text(county)
    dublin_district = extract_dublin_district(address) if (not county_upper or county_upper == "DUBLIN") else ""
    raw_parts = [p.strip() for p in address.split(",") if p.strip()]

    house_number = ""
    numbered_street = ""
    street_candidates: list[str] = []
    locality_candidates: list[str] = []

    for idx, part in enumerate(raw_parts):
        # Strip Land Registry folio tags like "DN15061 (PART OF)" or "CK12345F"
        cleaned_part = re.sub(r"\b(?:DN|CK|GY|LK|WD|KE|WW|MH|LH|WX|KK|TY|KY|CE|MO|DL|SO|RN|LM|LD|WH|OY|LS|CW|CN|MN)\d{3,}\w*\b|\(PART OF\)", " ", part, flags=re.IGNORECASE).strip()

        norm = normalize_text(cleaned_part)
        if not norm:
            continue
        if norm in {"IRELAND", "EIRE", "CO DUBLIN", "COUNTY DUBLIN"}:
            continue
        if re.fullmatch(r"(?:CO|COUNTY)\s+[A-Z]+", norm):
            continue
        # If the segment is just the county name:
        # - For Dublin, skip (too broad).
        # - For other counties (e.g. "CORK", "GALWAY", "LIMERICK", "WATERFORD"), keep as locality only if it's the county town/city
        if norm in _IRISH_COUNTY_NAMES:
            if norm != "DUBLIN" and idx == len(raw_parts) - 1:
                locality_candidates.append(norm)
            continue

        # Check if this part is just a Dublin postal district like "DUBLIN 14"
        if re.fullmatch(r"(?:DUBLIN\s*(?:6W|[1-9]|1[0-9]|2[0-4])|D0?(?:6W|[1-9]|1[0-9]|2[0-4]))", norm):
            locality_candidates.append(norm)
            continue

        # Strip trailing "DUBLIN 1", "CO. CORK", etc. glued onto a street segment without a comma
        p_stripped = cleaned_part
        while True:
            new_p = _TRAILING_NOISE_RE.sub("", p_stripped).strip(" ,-")
            if new_p == p_stripped:
                break
            p_stripped = new_p
        if not p_stripped:
            continue

        # Split road junctions like "CHURCHVIEW ROAD AND CHURCH ROAD"
        if " AND " in p_stripped.upper() or " & " in p_stripped:
            sub_roads = re.split(r"\s+(?:AND|&)\s+", p_stripped, flags=re.IGNORECASE)
            if len(sub_roads) == 2 and all(len(s.strip()) >= 4 for s in sub_roads):
                for sr in sub_roads:
                    st = normalize_street(sr)
                    if st:
                        street_candidates.append(st)
                continue

        # Try extracting leading house number (skipping "APT 4" / "BLOCK B")
        is_apt = bool(re.match(r"^(?:APT\.?|APARTMENT|FLAT|UNIT)\b", p_stripped, re.IGNORECASE))

        if not is_apt:
            no_prefix = _UNIT_PREFIX_RE.sub("", p_stripped).strip()
            m = _HOUSE_NUM_RE.match(no_prefix)
            if m and m.group(2).strip():
                st = normalize_street(m.group(2))
                if idx <= 1 and not house_number and st:
                    house_number = normalize_house_number(m.group(1).split()[0])
                    numbered_street = st
                if st:
                    street_candidates.append(st)
                continue

        # Strip "APT 4, 12 MAIN ST" or "APT 4 THE OAKS"
        if is_apt:
            rem = re.sub(r"^(?:APT\.?|APARTMENT|FLAT|UNIT)\s*[A-Z0-9/-]+\s*", "", p_stripped, flags=re.IGNORECASE).strip()
            if rem:
                st = normalize_street(rem)
                if st:
                    street_candidates.append(st)
            continue

        # Otherwise could be either a street/estate or a locality
        st = normalize_street(p_stripped)
        norm_clean = normalize_text(p_stripped)
        if st:
            if idx < len(raw_parts) - 1 or len(raw_parts) <= 2:
                street_candidates.append(st)
            locality_candidates.append(norm_clean)
            # For last non-county segment with double-space / missing comma (e.g. "BALMOSTON DONABATE"),
            # also add trailing word ONLY if it looks like a real place name (not a number or building word)
            words = norm_clean.split()
            _NON_LOCALITY_TAIL = {
                "ROAD", "STREET", "AVENUE", "DRIVE", "PARK", "LANE", "COURT", "PLACE", "DUBLIN",
                "CASTLE", "PLAZA", "LODGE", "HOUSE", "HALL", "MANOR", "SQUARE", "GREEN", "GATE",
                "VILLAGE", "CENTRE", "CENTER", "CROSS", "BRIDGE", "HILL", "WOOD", "WOODS", "VALE",
                "MEWS", "TERRACE", "TOWER", "BLOCK", "PHASE", "UPPER", "LOWER", "NORTH", "SOUTH",
                "EAST", "WEST", "VIEW", "CLOSE", "GROVE", "WALK", "WAY", "RISE", "ROW", "GARDENS",
                "CRESCENT", "HEIGHTS", "ESTATE", "COTTAGE", "VILLA", "APARTMENTS", "APARTMENT",
                "QUAY", "LAWN", "MEADOW", "MEADOWS", "DOWNS", "CHASE", "GLEN", "DALE", "BAY",
            }
            if (
                idx >= len(raw_parts) - 2
                and len(words) >= 2
                and words[-1].isalpha()
                and len(words[-1]) >= 4
                and words[-1] not in _NON_LOCALITY_TAIL
            ):
                locality_candidates.append(words[-1])

    # Deduplicate while preserving order
    street_candidates = list(dict.fromkeys(street_candidates))
    locality_candidates = list(dict.fromkeys(locality_candidates))

    return {
        "house_number": house_number,
        "numbered_street": numbered_street,
        "parts": raw_parts,
        "street_candidates": street_candidates,
        "locality_candidates": locality_candidates,
        "dublin_district": dublin_district,
    }
