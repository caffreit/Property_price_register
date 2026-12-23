"""Download address + location points from the National Planning Applications register.

Source: Dept. of Housing, data.gov.ie "National Planning Applications" (CC BY 4.0).
Applicant names and addresses are deliberately not requested.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

URL = (
    "https://services.arcgis.com/NzlPQPKn5QF9v2US/arcgis/rest/services/"
    "IrishPlanningApplications/FeatureServer/0/query"
)
OUT = Path(__file__).parent.parent / "geo_cache" / "planning_points.parquet"
FIELDS = [
    "OBJECTID", "PlanningAuthority", "DevelopmentAddress", "DevelopmentPostcode",
    "NumResidentialUnits", "OneOffHouse", "AreaofSite", "ReceivedDate",
]
PAGE = 2000


def _get(params: dict) -> dict:
    url = URL + "?" + urllib.parse.urlencode({**params, "f": "json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                j = json.load(r)
            if "error" not in j:
                return j
            err = j["error"]
        except OSError as e:
            err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Planning API failed for {params}: {err}")


def _page(offset: int) -> list[dict]:
    j = _get({
        "where": "1=1", "outFields": ",".join(FIELDS), "orderByFields": "OBJECTID",
        "resultOffset": offset, "resultRecordCount": PAGE, "outSR": 4326,
    })
    return [
        {**f["attributes"], "lat": g.get("y"), "lng": g.get("x")}
        for f in j["features"]
        for g in [f.get("geometry") or {}]
    ]


def main() -> None:
    total = _get({"where": "1=1", "returnCountOnly": "true"})["count"]
    with ThreadPoolExecutor(4) as ex:
        rows = [r for page in ex.map(_page, range(0, total, PAGE)) for r in page]
    df = pd.DataFrame(rows).drop_duplicates("OBJECTID")
    if len(df) < total * 0.99:
        raise RuntimeError(f"Expected {total:,} records, got {len(df):,}")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lng"] = pd.to_numeric(df["lng"], errors="coerce")
    df.to_parquet(OUT, index=False)
    print(f"Saved {len(df):,} planning points -> {OUT}")


if __name__ == "__main__":
    main()
