"""Build an All-Ireland full-history (2010-2025, 731k sales) interactive HTML map.

Works directly from disk (file://) with ZERO server required:
  - Embedded regular-hexagon national overview for every year 2010..2025 + All Years + 10-Yr Change
  - Animated Year Slider (2010 -> 2025) with Play/Pause
  - Lazy-loaded per-(County, Year) JSONP-style JS chunks in chunks/<County>_<Year>.js
    so zooming into any county/year renders individual street/rooftop dots on Leaflet Canvas
    in milliseconds, with option to load all 16 years (2010-2025) for any county!
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "geo_cache" / "ppr_all_geocoded.parquet"
OUT_DIR = PROJECT_ROOT / "plots" / "ireland_map"

PRECISION_CODES = {
    "rooftop_eircode": 0,
    "rooftop_address": 1,
    "street_interpolated": 2,
    "rooftop_building": 3,
    "street_exact": 4,
    "estate_or_place": 5,
    "street_fuzzy": 6,
    "townland_centroid": 7,
    "locality_centroid": 8,
    "routing_key_centroid": 9,
}
PRECISION_LABELS = {v: k for k, v in PRECISION_CODES.items()}

COUNTY_VIEWS = {
    "Carlow": [52.72, -6.84, 10],
    "Cavan": [53.98, -7.36, 10],
    "Clare": [52.86, -8.98, 10],
    "Cork": [51.92, -8.55, 9],
    "Donegal": [54.92, -7.95, 9],
    "Dublin": [53.35, -6.26, 11],
    "Galway": [53.30, -8.95, 9],
    "Kerry": [52.14, -9.58, 9],
    "Kildare": [53.18, -6.78, 10],
    "Kilkenny": [52.58, -7.23, 10],
    "Laois": [53.00, -7.32, 10],
    "Leitrim": [54.12, -8.02, 10],
    "Limerick": [52.56, -8.68, 10],
    "Longford": [53.72, -7.78, 10],
    "Louth": [53.92, -6.48, 10],
    "Mayo": [53.88, -9.35, 9],
    "Meath": [53.62, -6.68, 10],
    "Monaghan": [54.18, -6.92, 10],
    "Offaly": [53.24, -7.60, 10],
    "Roscommon": [53.72, -8.24, 10],
    "Sligo": [54.18, -8.56, 10],
    "Tipperary": [52.64, -7.92, 9],
    "Waterford": [52.20, -7.48, 10],
    "Westmeath": [53.52, -7.45, 10],
    "Wexford": [52.47, -6.54, 10],
    "Wicklow": [52.98, -6.36, 10],
}


def _latlon_to_merc(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = 6378137.0
    x = np.radians(lon) * r
    y = np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0)) * r
    return x, y


def _merc_to_latlon(x: float, y: float) -> tuple[float, float]:
    r = 6378137.0
    lon = math.degrees(x / r)
    lat = math.degrees(2.0 * math.atan(math.exp(y / r)) - math.pi / 2.0)
    return round(lat, 5), round(lon, 5)


def _pointy_hex_bin(x: np.ndarray, y: np.ndarray, size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact axial hex coordinates (q, r) for pointy-top regular hexagons in Web Mercator meters."""
    qf = (math.sqrt(3.0) / 3.0 * x - 1.0 / 3.0 * y) / size_m
    rf = (2.0 / 3.0 * y) / size_m
    sf = -qf - rf

    q = np.round(qf)
    r = np.round(rf)
    s = np.round(sf)

    q_diff = np.abs(q - qf)
    r_diff = np.abs(r - rf)
    s_diff = np.abs(s - sf)

    m1 = (q_diff > r_diff) & (q_diff > s_diff)
    m2 = (~m1) & (r_diff > s_diff)
    q = np.where(m1, -r - s, q)
    r = np.where(m2, -q - s, r)
    return q.astype(np.int32), r.astype(np.int32)


def _hex_center_merc(q: int, r: int, size_m: float) -> tuple[float, float]:
    cx = size_m * math.sqrt(3.0) * (q + r / 2.0)
    cy = size_m * 1.5 * r
    return cx, cy


def _build_hex_summary(df: pd.DataFrame, hex_size_m: float = 8500.0) -> dict:
    """
    Build regular-hexagon median prices across all of Ireland for:
      - every individual year 2010..2025
      - 'all' (2010-2025 combined)
      - 'chg10' (10-year % change 2014-15 -> 2024-25)
    """
    sub = df[
        (df["Not Full Market Price"] == "No")
        & (df["Price"] >= 25_000)
        & (df["Price"] <= 5_000_000)
        & (df["geo_precision"] != "routing_key_centroid")
    ].copy()
    x, y = _latlon_to_merc(sub["lat"].to_numpy(), sub["lng"].to_numpy())
    q, r = _pointy_hex_bin(x, y, hex_size_m)
    sub["hq"] = q
    sub["hr"] = r

    # Assign compact integer hex IDs and compute exact 6-vertex lat/lng polygons once
    unique_qr = sub[["hq", "hr"]].drop_duplicates().reset_index(drop=True)
    qr_to_id = {(int(row.hq), int(row.hr)): i for i, row in enumerate(unique_qr.itertuples(index=False))}
    sub["hid"] = [qr_to_id[(int(a), int(b))] for a, b in zip(sub["hq"], sub["hr"])]

    # Store each hex's center [lat, lng] + vertices in Mercator? Storing center [lat, lng] + radius_m in JS
    # or exact 6 vertices? Storing exact 6-vertex lat/lng list for ~1,500 hexes is only ~150 KB!
    hex_polys = []
    for row in unique_qr.itertuples(index=False):
        cx, cy = _hex_center_merc(int(row.hq), int(row.hr), hex_size_m)
        verts = []
        for k in range(6):
            ang = math.radians(60 * k - 30)
            vx = cx + hex_size_m * math.cos(ang)
            vy = cy + hex_size_m * math.sin(ang)
            vlat, vlon = _merc_to_latlon(vx, vy)
            verts.append([vlat, vlon])
        hex_polys.append(verts)

    by_year: dict[str, list] = {}
    for yr, grp in sub.groupby("year"):
        agg = grp.groupby("hid")["Price"].agg(n="size", med="median")
        agg = agg[agg["n"] >= 2]
        by_year[str(int(yr))] = [
            [int(hid), int(round(row.med)), int(row.n)]
            for hid, row in agg.iterrows()
        ]

    # All-years combined
    agg_all = sub.groupby("hid")["Price"].agg(n="size", med="median")
    agg_all = agg_all[agg_all["n"] >= 5]
    by_year["all"] = [
        [int(hid), int(round(row.med)), int(row.n)]
        for hid, row in agg_all.iterrows()
    ]

    # 10-year change (2014-15 vs 2024-25)
    old = sub[sub["year"].isin([2014, 2015])].groupby("hid")["Price"].agg(n_old="size", med_old="median")
    new = sub[sub["year"].isin([2024, 2025])].groupby("hid")["Price"].agg(n_new="size", med_new="median")
    both = old.join(new, how="inner")
    both = both[(both["n_old"] >= 3) & (both["n_new"] >= 3)]
    chg10 = [
        [
            int(hid),
            int(round((row.med_new / row.med_old - 1.0) * 100.0)),
            int(round(row.med_old)),
            int(round(row.med_new)),
            int(row.n_old + row.n_new),
        ]
        for hid, row in both.iterrows()
    ]

    # Yearly national medians for the HUD
    nat_by_year = {
        str(int(yr)): [int(len(grp)), int(round(grp["Price"].median()))]
        for yr, grp in sub.groupby("year")
    }
    nat_by_year["all"] = [int(len(sub)), int(round(sub["Price"].median()))]

    print(f"Built {len(hex_polys):,} regular national hexagons across 2010–2025 + {len(chg10):,} 10-yr change hexes")
    return {
        "polys": hex_polys,
        "byYear": by_year,
        "chg10": chg10,
        "natByYear": nat_by_year,
    }


def _export_county_year_chunks(df: pd.DataFrame, chunks_dir: Path) -> dict:
    """Export compact JSONP-style JS chunks per (County, Year) so file:// works with zero server."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale chunks
    for old_f in chunks_dir.glob("*.js"):
        old_f.unlink()

    manifest: dict[str, dict[str, int]] = {}
    total_files = 0
    total_bytes = 0

    df_out = df.copy()
    df_out["is_new"] = (
        df_out["Description of Property"].fillna("").str.startswith("New")
        | df_out["Description of Property"].fillna("").str.contains("Nua")
    ).astype(int)
    df_out["prec_code"] = df_out["geo_precision"].map(lambda p: PRECISION_CODES.get(p, 9)).astype(int)
    df_out["fmp"] = (df_out["Not Full Market Price"] == "No").astype(int)
    df_out["dt_str"] = df_out["date_of_sale"].dt.strftime("%Y-%m-%d")

    for (county, yr), grp in df_out.groupby(["County", "year"], sort=True):
        c_str = str(county)
        y_str = str(int(yr))
        rows = [
            [
                round(float(la), 5),
                round(float(lo), 5),
                int(round(pr)),
                dt,
                int(nw),
                int(pc),
                int(fm),
                ad,
                ec,
                ml,
            ]
            for la, lo, pr, dt, nw, pc, fm, ad, ec, ml in zip(
                grp["lat"].to_numpy(),
                grp["lng"].to_numpy(),
                grp["Price"].to_numpy(),
                grp["dt_str"].tolist(),
                grp["is_new"].tolist(),
                grp["prec_code"].tolist(),
                grp["fmp"].tolist(),
                grp["Address"].fillna("").astype(str).tolist(),
                grp["Eircode"].fillna("").astype(str).tolist(),
                grp["matched_label"].fillna("").astype(str).tolist(),
            )
        ]
        fname = f"{c_str}_{y_str}.js"
        fpath = chunks_dir / fname
        payload = f"window.__PPR_CHUNK__({json.dumps(c_str)},{y_str},{json.dumps(rows, separators=(',', ':'))});"
        fpath.write_text(payload, encoding="utf-8")
        total_files += 1
        total_bytes += fpath.stat().st_size
        manifest.setdefault(c_str, {})[y_str] = len(rows)

    print(f"Exported {total_files} lazy JS chunks ({total_bytes / 1024 / 1024:.1f} MB total) -> {chunks_dir}")
    return manifest


def build_ireland_interactive_map(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path = OUT_DIR,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(input_path)
    df = df.dropna(subset=["lat", "lng"]).copy()
    print(f"Loaded {len(df):,} geocoded All-Ireland sales ({df['year'].min()}–{df['year'].max()})")

    hex_summary = _build_hex_summary(df, hex_size_m=8500.0)
    manifest = _export_county_year_chunks(df, out_dir / "chunks")
    counties = sorted(manifest.keys())
    years = sorted(int(y) for y in df["year"].unique())

    county_options = '<option value="ALL">All Ireland (Hex Overview)</option>' + "".join(
        f'<option value="{c}">{c}</option>' for c in counties
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Ireland Property Price Explorer (2010–2025)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #0e131b; color: #e2e8f0; font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  #map {{ width: 100%; height: 100%; }}

  .panel {{
    position: absolute; top: 12px; left: 12px; z-index: 1000;
    width: 332px; max-height: calc(100vh - 24px); overflow-y: auto;
    background: rgba(15, 22, 34, 0.94); backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 12px;
    padding: 14px; box-shadow: 0 14px 36px rgba(0,0,0,0.48);
    font-size: 12.5px;
  }}
  .panel h1 {{ font-size: 15px; font-weight: 700; color: #f8fafc; letter-spacing: -0.01em; }}
  .panel .sub {{ font-size: 11px; color: #94a3b8; margin-bottom: 10px; }}

  .stats-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px; }}
  .stat-box {{ background: rgba(30, 41, 59, 0.78); border: 1px solid rgba(148,163,184,0.16); border-radius: 8px; padding: 8px 10px; }}
  .stat-box .lbl {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; }}
  .stat-box .val {{ font-size: 16px; font-weight: 700; color: #f8fafc; font-variant-numeric: tabular-nums; margin-top: 1px; }}

  .section {{ margin-bottom: 10px; }}
  .section label.hdr {{ display: flex; justify-content: space-between; font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; margin-bottom: 4px; }}
  .btn-group {{ display: flex; gap: 4px; flex-wrap: wrap; }}
  .btn {{
    flex: 1; min-width: 56px; padding: 5px 7px; border-radius: 6px;
    border: 1px solid rgba(148,163,184,0.22); background: rgba(30,41,59,0.72);
    color: #cbd5e1; font-size: 11.5px; cursor: pointer; text-align: center;
    transition: all 0.12s;
  }}
  .btn:hover {{ background: rgba(51,65,85,0.92); color: #fff; }}
  .btn.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }}
  .btn.accent {{ background: #0f766e; border-color: #14b8a6; color: #fff; font-weight: 600; }}
  .btn.accent:hover {{ background: #115e59; }}

  .year-bar {{ display: flex; align-items: center; gap: 8px; }}
  .year-bar input[type="range"] {{ flex: 1; accent-color: #3b82f6; cursor: pointer; }}
  .year-pill {{ font-size: 13px; font-weight: 700; color: #38bdf8; min-width: 44px; text-align: right; font-variant-numeric: tabular-nums; }}

  .inputs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  input[type="text"], input[type="number"], select {{
    width: 100%; padding: 6px 8px; border-radius: 6px;
    border: 1px solid rgba(148,163,184,0.24); background: rgba(15,23,42,0.92);
    color: #f1f5f9; font-size: 12px;
  }}
  .check-row {{ display: flex; align-items: center; gap: 7px; margin-top: 6px; color: #cbd5e1; font-size: 12px; cursor: pointer; }}
  .status-msg {{ font-size: 11px; color: #38bdf8; margin-top: 5px; min-height: 15px; }}

  .legend {{
    position: absolute; bottom: 18px; right: 12px; z-index: 1000;
    background: rgba(15, 22, 34, 0.93); backdrop-filter: blur(8px);
    border: 1px solid rgba(148,163,184,0.22); border-radius: 10px;
    padding: 10px 12px; font-size: 11.5px; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
  }}
  .legend-title {{ font-weight: 600; color: #f8fafc; margin-bottom: 6px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .leg-item {{ display: flex; align-items: center; gap: 7px; margin: 3px 0; color: #cbd5e1; }}
  .swatch {{ width: 11px; height: 11px; border-radius: 3px; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.22); }}

  .leaflet-popup-content-wrapper {{ background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 10px; }}
  .leaflet-popup-tip {{ background: #0f172a; }}
  .pop-price {{ font-size: 17px; font-weight: 700; color: #38bdf8; margin-bottom: 3px; }}
  .pop-addr {{ font-size: 12.5px; font-weight: 600; color: #f8fafc; margin-bottom: 6px; line-height: 1.35; }}
  .pop-meta {{ font-size: 11.5px; color: #94a3b8; line-height: 1.5; }}
  .pop-meta b {{ color: #cbd5e1; }}
  .pill {{ display: inline-block; padding: 1px 6px; border-radius: 4px; background: #1e293b; border: 1px solid #334155; font-size: 10.5px; color: #cbd5e1; }}
</style>
</head>
<body>
<div id="map"></div>

<div class="panel">
  <h1>Ireland Property Price Explorer</h1>
  <div class="sub">2010–2025 PPR · 731,446 geocoded sales across 26 counties</div>

  <div class="stats-row">
    <div class="stat-box">
      <div class="lbl" id="lbl-count">Sales Shown</div>
      <div class="val" id="stat-count">—</div>
    </div>
    <div class="stat-box">
      <div class="lbl" id="lbl-median">Median Price</div>
      <div class="val" id="stat-median">—</div>
    </div>
  </div>

  <div class="section">
    <label class="hdr">Map Mode</label>
    <div class="btn-group" id="mode-btns">
      <button class="btn active" data-mode="hex">Hexes</button>
      <button class="btn" data-mode="chg10">10-Yr %</button>
      <button class="btn" data-mode="dots">Street Dots</button>
    </div>
  </div>

  <div class="section" id="year-section">
    <label class="hdr">
      <span>Year</span>
      <span id="year-label" style="color:#38bdf8;">2025</span>
    </label>
    <div class="year-bar">
      <button class="btn" id="play-btn" style="flex:0 0 58px;">▶ Play</button>
      <input type="range" id="year-slider" min="{years[0]}" max="{years[-1]}" value="{years[-1]}" step="1" />
    </div>
    <div class="btn-group" style="margin-top:5px;">
      <button class="btn" id="all-years-btn">All 2010–25 (Hexes)</button>
      <button class="btn accent" id="load-16yr-btn" style="display:none;">Load All 16 Yrs</button>
    </div>
  </div>

  <div class="section">
    <label class="hdr">County (Select to inspect individual street dots)</label>
    <select id="county-select">
      {county_options}
    </select>
    <div class="status-msg" id="status-msg"></div>
  </div>

  <div id="dot-filters" style="display:none;">
    <div class="section">
      <label class="hdr">Search Street / Town / Eircode</label>
      <input type="text" id="search-input" placeholder="e.g. Kinsale, Salthill, D04, Main St..." />
    </div>

    <div class="section">
      <label class="hdr">Property Type &amp; Precision</label>
      <div class="inputs">
        <select id="type-select">
          <option value="all">All Types</option>
          <option value="0">Second-Hand</option>
          <option value="1">New Build</option>
        </select>
        <select id="prec-select">
          <option value="7" selected>Street / Townland+</option>
          <option value="3">Rooftop only</option>
          <option value="9">All Matched</option>
        </select>
      </div>
    </div>

    <div class="section">
      <label class="hdr">Price Range (€)</label>
      <div class="inputs">
        <input type="number" id="price-min" placeholder="Min €" step="25000" />
        <input type="number" id="price-max" placeholder="Max €" step="25000" />
      </div>
      <label class="check-row">
        <input type="checkbox" id="fmp-only" checked />
        Full market price sales only
      </label>
    </div>
  </div>

  <div class="section">
    <label class="hdr">Quick Jump</label>
    <div class="btn-group" style="margin-bottom:4px;">
      <button class="btn" onclick="jumpIreland()">All Ireland</button>
      <button class="btn" onclick="jumpCounty('Dublin')">Dublin</button>
      <button class="btn" onclick="jumpCounty('Cork')">Cork</button>
      <button class="btn" onclick="jumpCounty('Galway')">Galway</button>
    </div>
    <div class="btn-group">
      <button class="btn" onclick="jumpCounty('Limerick')">Limerick</button>
      <button class="btn" onclick="jumpCounty('Kerry')">Kerry</button>
      <button class="btn" onclick="jumpCounty('Mayo')">Mayo</button>
      <button class="btn" onclick="jumpCounty('Donegal')">Donegal</button>
    </div>
  </div>

  <div class="section" style="margin-bottom:0;">
    <label class="hdr">Basemap</label>
    <div class="btn-group" id="basemap-btns">
      <button class="btn active" data-bm="dark">Dark</button>
      <button class="btn" data-bm="light">Light</button>
      <button class="btn" data-bm="osm">OSM</button>
    </div>
  </div>
</div>

<div class="legend" id="legend-box"></div>

<script>
const PRECISION_LABELS = {json.dumps(PRECISION_LABELS)};
const COUNTY_VIEWS = {json.dumps(COUNTY_VIEWS)};
const MANIFEST = {json.dumps(manifest, separators=(",", ":"))};
const HEX_DATA = {json.dumps(hex_summary, separators=(",", ":"))};
const ALL_YEARS = {json.dumps(years)};

const chunkCache = {{}};
const pendingCallbacks = {{}};

window.__PPR_CHUNK__ = function(county, year, rows) {{
  const key = county + '_' + year;
  chunkCache[key] = rows;
  if (pendingCallbacks[key]) {{
    pendingCallbacks[key].forEach(fn => fn(rows));
    delete pendingCallbacks[key];
  }}
}};

function loadChunk(county, year) {{
  const key = county + '_' + year;
  if (chunkCache[key]) return Promise.resolve(chunkCache[key]);
  if (!MANIFEST[county] || !MANIFEST[county][String(year)]) return Promise.resolve([]);
  return new Promise(resolve => {{
    if (!pendingCallbacks[key]) {{
      pendingCallbacks[key] = [resolve];
      const sc = document.createElement('script');
      sc.src = 'chunks/' + encodeURIComponent(county) + '_' + year + '.js';
      sc.onerror = () => {{
        chunkCache[key] = [];
        const cbs = pendingCallbacks[key] || [];
        delete pendingCallbacks[key];
        cbs.forEach(fn => fn([]));
      }};
      document.head.appendChild(sc);
    }} else {{
      pendingCallbacks[key].push(resolve);
    }}
  }});
}}

function priceColor(p) {{
  if (p < 180000) return '#22c55e';
  if (p < 280000) return '#14b8a6';
  if (p < 400000) return '#38bdf8';
  if (p < 550000) return '#facc15';
  if (p < 800000) return '#f97316';
  return '#ec4899';
}}

function changeColor(pct) {{
  if (pct < 70) return '#2563eb';
  if (pct < 100) return '#06b6d4';
  if (pct < 130) return '#facc15';
  if (pct < 160) return '#f97316';
  return '#ef4444';
}}

function fmtEuro(v) {{ return '€' + Math.round(v).toLocaleString('en-IE'); }}
function fmtShort(v) {{
  if (v >= 1000000) return '€' + (v / 1000000).toFixed(2) + 'M';
  return '€' + Math.round(v / 1000) + 'k';
}}

const map = L.map('map', {{ center: [53.35, -7.95], zoom: 7, preferCanvas: true }});
const basemaps = {{
  dark: L.layerGroup([
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution: '&copy; Esri', maxZoom: 16 }}),
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16, opacity: 0.85 }}),
  ]),
  light: L.layerGroup([
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution: '&copy; Esri', maxZoom: 16 }}),
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 16, opacity: 0.85 }}),
  ]),
  osm: L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ attribution: '&copy; OpenStreetMap', maxZoom: 19 }}),
}};
let activeBasemap = basemaps.dark.addTo(map);
const canvasRenderer = L.canvas({{ padding: 0.5 }});
const hexLayer = L.layerGroup().addTo(map);
const dotsLayer = L.layerGroup().addTo(map);

let currentMode = 'hex';
let useAllYearsHex = false;
let loadedAllYearsForCounty = null;
let playTimer = null;

function updateLegend() {{
  const box = document.getElementById('legend-box');
  if (currentMode === 'chg10') {{
    box.innerHTML = `
      <div class="legend-title">10-Year % Change</div>
      <div class="leg-item"><span class="swatch" style="background:#2563eb;"></span>&lt; +70%</div>
      <div class="leg-item"><span class="swatch" style="background:#06b6d4;"></span>+70% – +100%</div>
      <div class="leg-item"><span class="swatch" style="background:#facc15;"></span>+100% – +130%</div>
      <div class="leg-item"><span class="swatch" style="background:#f97316;"></span>+130% – +160%</div>
      <div class="leg-item"><span class="swatch" style="background:#ef4444;"></span>+160%+</div>
    `;
  }} else {{
    box.innerHTML = `
      <div class="legend-title">Sale Price (€)</div>
      <div class="leg-item"><span class="swatch" style="background:#22c55e;"></span>&lt; €180k</div>
      <div class="leg-item"><span class="swatch" style="background:#14b8a6;"></span>€180k – €280k</div>
      <div class="leg-item"><span class="swatch" style="background:#38bdf8;"></span>€280k – €400k</div>
      <div class="leg-item"><span class="swatch" style="background:#facc15;"></span>€400k – €550k</div>
      <div class="leg-item"><span class="swatch" style="background:#f97316;"></span>€550k – €800k</div>
      <div class="leg-item"><span class="swatch" style="background:#ec4899;"></span>€800k+</div>
    `;
  }}
}}

function renderHexes() {{
  hexLayer.clearLayers();
  dotsLayer.clearLayers();
  updateLegend();

  if (currentMode === 'chg10') {{
    const rows = HEX_DATA.chg10;
    let totalSales = 0;
    const pcts = [];
    for (let i = 0; i < rows.length; i++) {{
      const [hid, pct, mOld, mNew, n] = rows[i];
      totalSales += n;
      pcts.push(pct);
      const poly = L.polygon(HEX_DATA.polys[hid], {{
        renderer: canvasRenderer,
        color: '#0e131b', weight: 0.7,
        fillColor: changeColor(pct), fillOpacity: 0.78,
      }});
      poly.bindPopup(
        `<div class="pop-price">${{pct >= 0 ? '+' : ''}}${{pct}}%</div>` +
        `<div class="pop-addr">10-Year Change (2014–15 → 2024–25)</div>` +
        `<div class="pop-meta"><b>2014–15 median:</b> ${{fmtEuro(mOld)}}<br/>` +
        `<b>2024–25 median:</b> ${{fmtEuro(mNew)}}<br/><b>Combined sales:</b> ${{n.toLocaleString('en-IE')}}</div>`
      );
      hexLayer.addLayer(poly);
    }}
    pcts.sort((a,b) => a - b);
    document.getElementById('lbl-count').textContent = 'Active Hexes';
    document.getElementById('lbl-median').textContent = 'Median 10-Yr %';
    document.getElementById('stat-count').textContent = rows.length.toLocaleString('en-IE');
    document.getElementById('stat-median').textContent = '+' + (pcts[Math.floor(pcts.length/2)] || 0) + '%';
    return;
  }}

  const yrKey = useAllYearsHex ? 'all' : String(document.getElementById('year-slider').value);
  document.getElementById('year-label').textContent = useAllYearsHex ? '2010–2025' : yrKey;
  const rows = HEX_DATA.byYear[yrKey] || [];
  for (let i = 0; i < rows.length; i++) {{
    const [hid, med, n] = rows[i];
    const poly = L.polygon(HEX_DATA.polys[hid], {{
      renderer: canvasRenderer,
      color: '#0e131b', weight: 0.65,
      fillColor: priceColor(med), fillOpacity: 0.78,
    }});
    poly.bindPopup(
      `<div class="pop-price">${{fmtEuro(med)}}</div>` +
      `<div class="pop-addr">Regular Hex Median (${{useAllYearsHex ? '2010–2025' : yrKey}})</div>` +
      `<div class="pop-meta"><b>Full-market sales:</b> ${{n.toLocaleString('en-IE')}}</div>`
    );
    hexLayer.addLayer(poly);
  }}
  const nat = HEX_DATA.natByYear[yrKey] || [0, 0];
  document.getElementById('lbl-count').textContent = 'National Sales';
  document.getElementById('lbl-median').textContent = 'National Median';
  document.getElementById('stat-count').textContent = nat[0].toLocaleString('en-IE');
  document.getElementById('stat-median').textContent = fmtShort(nat[1]);
}}

async function renderDots() {{
  hexLayer.clearLayers();
  dotsLayer.clearLayers();
  updateLegend();

  const county = document.getElementById('county-select').value;
  const statusEl = document.getElementById('status-msg');
  if (county === 'ALL') {{
    statusEl.textContent = 'Pick any county above to load individual street-level sales.';
    document.getElementById('stat-count').textContent = '—';
    document.getElementById('stat-median').textContent = '—';
    return;
  }}

  const yr = parseInt(document.getElementById('year-slider').value, 10);
  const allMode = (loadedAllYearsForCounty === county);
  document.getElementById('year-label').textContent = allMode ? '2010–2025' : String(yr);

  let rows = [];
  if (allMode) {{
    statusEl.textContent = `Loading all 16 years for ${{county}}...`;
    const chunks = await Promise.all(ALL_YEARS.map(y => loadChunk(county, y)));
    rows = chunks.flat();
  }} else {{
    statusEl.textContent = `Loading ${{county}} (${{yr}})...`;
    rows = await loadChunk(county, yr);
  }}

  const q = document.getElementById('search-input').value.trim().toUpperCase();
  const tp = document.getElementById('type-select').value;
  const maxPrec = parseInt(document.getElementById('prec-select').value, 10);
  const pMin = parseFloat(document.getElementById('price-min').value);
  const pMax = parseFloat(document.getElementById('price-max').value);
  const fmpOnly = document.getElementById('fmp-only').checked;

  const prices = [];
  const z = map.getZoom();
  const radius = z >= 14 ? 5.2 : z >= 12 ? 3.8 : 2.8;
  let firstHit = null;
  let rendered = 0;
  const MAX_DRAW = 55000;

  for (let i = 0; i < rows.length; i++) {{
    const s = rows[i];
    if (s[5] > maxPrec) continue;
    if (fmpOnly && s[6] !== 1) continue;
    if (tp !== 'all' && String(s[4]) !== tp) continue;
    if (!Number.isNaN(pMin) && s[2] < pMin) continue;
    if (!Number.isNaN(pMax) && s[2] > pMax) continue;
    if (q && !s[7].toUpperCase().includes(q) && !s[8].toUpperCase().includes(q) && !s[9].toUpperCase().includes(q)) continue;

    prices.push(s[2]);
    if (!firstHit) firstHit = [s[0], s[1]];

    if (rendered < MAX_DRAW) {{
      rendered++;
      const m = L.circleMarker([s[0], s[1]], {{
        renderer: canvasRenderer,
        radius,
        fillColor: priceColor(s[2]),
        color: '#0e131b',
        weight: z >= 14 ? 0.7 : 0.25,
        fillOpacity: 0.78,
      }});
      m.bindPopup(() => (
        `<div class="pop-price">${{fmtEuro(s[2])}}</div>` +
        `<div class="pop-addr">${{s[7]}}</div>` +
        `<div class="pop-meta">` +
        `<b>Date:</b> ${{s[3]}} · <b>Type:</b> ${{s[4] === 1 ? 'New Build' : 'Second-Hand'}}<br/>` +
        (s[8] ? `<b>Eircode:</b> ${{s[8]}}<br/>` : '') +
        `<b>Geo:</b> <span class="pill">${{PRECISION_LABELS[s[5]]}}</span> ${{s[9]}}` +
        `</div>`
      ));
      dotsLayer.addLayer(m);
    }}
  }}

  document.getElementById('lbl-count').textContent = `${{county}} Sales`;
  document.getElementById('lbl-median').textContent = 'Median Price';
  document.getElementById('stat-count').textContent = prices.length.toLocaleString('en-IE');
  if (prices.length > 0) {{
    prices.sort((a,b) => a - b);
    document.getElementById('stat-median').textContent = fmtShort(prices[Math.floor(prices.length / 2)]);
  }} else {{
    document.getElementById('stat-median').textContent = '—';
  }}

  statusEl.textContent = prices.length > MAX_DRAW
    ? `Showing first ${{MAX_DRAW.toLocaleString()}} of ${{prices.length.toLocaleString()}} dots (narrow with search/year)`
    : `${{county}} · ${{allMode ? 'All 2010–2025' : yr}} loaded (${{prices.length.toLocaleString()}} sales)`;

  if (q.length >= 3 && firstHit && prices.length > 0 && prices.length <= 2500) {{
    map.setView(firstHit, Math.max(map.getZoom(), 14));
  }}
}}

function setMode(mode) {{
  currentMode = mode;
  document.querySelectorAll('#mode-btns .btn').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  document.getElementById('dot-filters').style.display = (mode === 'dots') ? 'block' : 'none';
  document.getElementById('year-section').style.display = (mode === 'chg10') ? 'none' : 'block';
  document.getElementById('all-years-btn').style.display = (mode === 'hex') ? 'block' : 'none';
  document.getElementById('load-16yr-btn').style.display = (mode === 'dots' && document.getElementById('county-select').value !== 'ALL') ? 'block' : 'none';
  if (mode !== 'hex' && playTimer) stopPlay();
  if (mode === 'dots') renderDots(); else renderHexes();
}}

function jumpIreland() {{
  document.getElementById('county-select').value = 'ALL';
  loadedAllYearsForCounty = null;
  map.setView([53.35, -7.95], 7, {{ animate: true }});
  setMode('hex');
}}

function jumpCounty(c) {{
  document.getElementById('county-select').value = c;
  loadedAllYearsForCounty = null;
  const v = COUNTY_VIEWS[c];
  if (v) map.setView([v[0], v[1]], v[2], {{ animate: true }});
  setMode('dots');
}}

function stopPlay() {{
  clearInterval(playTimer);
  playTimer = null;
  document.getElementById('play-btn').textContent = '▶ Play';
}}

document.getElementById('play-btn').addEventListener('click', () => {{
  if (playTimer) {{ stopPlay(); return; }}
  useAllYearsHex = false;
  loadedAllYearsForCounty = null;
  document.getElementById('all-years-btn').classList.remove('active');
  const sl = document.getElementById('year-slider');
  if (parseInt(sl.value, 10) >= ALL_YEARS[ALL_YEARS.length - 1]) sl.value = ALL_YEARS[0];
  document.getElementById('play-btn').textContent = '❚❚ Pause';
  playTimer = setInterval(() => {{
    let v = parseInt(sl.value, 10) + 1;
    if (v > ALL_YEARS[ALL_YEARS.length - 1]) v = ALL_YEARS[0];
    sl.value = v;
    if (currentMode === 'dots') renderDots(); else renderHexes();
  }}, 750);
}});

document.getElementById('year-slider').addEventListener('input', () => {{
  useAllYearsHex = false;
  loadedAllYearsForCounty = null;
  document.getElementById('all-years-btn').classList.remove('active');
  document.getElementById('load-16yr-btn').classList.remove('active');
  if (currentMode === 'dots') renderDots(); else renderHexes();
}});

document.getElementById('all-years-btn').addEventListener('click', () => {{
  stopPlay();
  useAllYearsHex = !useAllYearsHex;
  document.getElementById('all-years-btn').classList.toggle('active', useAllYearsHex);
  renderHexes();
}});

document.getElementById('load-16yr-btn').addEventListener('click', () => {{
  stopPlay();
  const c = document.getElementById('county-select').value;
  if (c === 'ALL') return;
  loadedAllYearsForCounty = (loadedAllYearsForCounty === c) ? null : c;
  document.getElementById('load-16yr-btn').classList.toggle('active', loadedAllYearsForCounty === c);
  renderDots();
}});

document.getElementById('county-select').addEventListener('change', (e) => {{
  const c = e.target.value;
  loadedAllYearsForCounty = null;
  document.getElementById('load-16yr-btn').classList.remove('active');
  if (c === 'ALL') {{
    map.setView([53.35, -7.95], 7, {{ animate: true }});
    setMode('hex');
  }} else {{
    const v = COUNTY_VIEWS[c];
    if (v) map.setView([v[0], v[1]], v[2], {{ animate: true }});
    setMode('dots');
  }}
}});

document.querySelectorAll('#mode-btns .btn').forEach(btn => {{
  btn.addEventListener('click', () => setMode(btn.dataset.mode));
}});

document.querySelectorAll('#basemap-btns .btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#basemap-btns .btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    map.removeLayer(activeBasemap);
    activeBasemap = basemaps[btn.dataset.bm].addTo(map);
  }});
}});

let searchTimer = null;
document.getElementById('search-input').addEventListener('input', () => {{
  clearTimeout(searchTimer);
  searchTimer = setTimeout(renderDots, 240);
}});
['type-select', 'prec-select', 'price-min', 'price-max', 'fmp-only'].forEach(id => {{
  document.getElementById(id).addEventListener('change', renderDots);
}});

setMode('hex');
</script>
</body>
</html>
"""

    index_path = out_dir / "index.html"
    index_path.write_text(html, encoding="utf-8")
    size_mb = index_path.stat().st_size / (1024 * 1024)
    print(f"Saved All-Ireland 2010–2025 interactive explorer -> {index_path} ({size_mb:.2f} MB)")
    return index_path


if __name__ == "__main__":
    build_ireland_interactive_map()
