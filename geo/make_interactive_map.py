"""Build a fast, self-contained interactive zoomable Dublin property price map (Leaflet Canvas)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "geo_cache" / "dublin_2024_2025_geocoded.parquet"
DEFAULT_OUT = PROJECT_ROOT / "plots" / "dublin_2024_2025_map.html"

PRECISION_CODES = {
    "rooftop_eircode": 0,
    "rooftop_address": 1,
    "street_interpolated": 2,
    "rooftop_building": 3,
    "street_exact": 4,
    "estate_or_place": 5,
    "street_fuzzy": 6,
    "locality_centroid": 7,
    "routing_key_centroid": 8,
}
PRECISION_LABELS = {v: k for k, v in PRECISION_CODES.items()}


def _build_grid_cells(df: pd.DataFrame, cell_deg_lat: float = 0.0055, cell_deg_lng: float = 0.009) -> list[list]:
    """Build ~600m rectangular grid cells of median full-market prices for zoom-out overview."""
    sub = df[
        (df["Not Full Market Price"] == "No")
        & (df["geo_precision"].isin([
            "rooftop_eircode", "rooftop_address", "street_interpolated",
            "rooftop_building", "street_exact", "estate_or_place", "street_fuzzy",
        ]))
        & (df["Price"] >= 50_000)
        & (df["Price"] <= 5_000_000)
    ].copy()
    sub["gx"] = np.floor(sub["lat"] / cell_deg_lat).astype(int)
    sub["gy"] = np.floor(sub["lng"] / cell_deg_lng).astype(int)

    cells = []
    for (gx, gy), grp in sub.groupby(["gx", "gy"]):
        if len(grp) < 3:
            continue
        lat0 = round(gx * cell_deg_lat, 5)
        lng0 = round(gy * cell_deg_lng, 5)
        lat1 = round((gx + 1) * cell_deg_lat, 5)
        lng1 = round((gy + 1) * cell_deg_lng, 5)
        med = int(round(grp["Price"].median()))
        cells.append([lat0, lng0, lat1, lng1, med, int(len(grp))])
    return cells


def build_interactive_map(
    input_path: Path = DEFAULT_INPUT,
    out_path: Path = DEFAULT_OUT,
) -> Path:
    df = pd.read_parquet(input_path)
    df = df.dropna(subset=["lat", "lng"]).copy()

    # Compact point encoding:
    # [lat, lng, price_int, yyyymmdd, type_code(0=SH,1=New), prec_code, fmp(1=FullMarket,0=Not), addr, eircode, matched]
    points = []
    for r in df.itertuples(index=False):
        desc = str(getattr(r, "_4", "") or "")
        # Safer direct column access via index? Let's use zip below for guaranteed column safety
        pass

    lats = np.round(df["lat"].to_numpy(), 5)
    lngs = np.round(df["lng"].to_numpy(), 5)
    prices = np.round(df["Price"].to_numpy()).astype(int)
    dates = df["date_of_sale"].dt.strftime("%Y-%m-%d").tolist()
    is_new = (df["Description of Property"].fillna("").str.startswith("New") | df["Description of Property"].fillna("").str.contains("Nua")).astype(int).tolist()
    precs = df["geo_precision"].map(lambda p: PRECISION_CODES.get(p, 8)).astype(int).tolist()
    fmp = (df["Not Full Market Price"] == "No").astype(int).tolist()
    addrs = df["Address"].fillna("").astype(str).tolist()
    ecs = df["Eircode"].fillna("").astype(str).tolist()
    matched = df["matched_label"].fillna("").astype(str).tolist()

    points = [
        [float(la), float(lo), int(pr), dt, int(nw), int(pc), int(fm), ad, ec, ml]
        for la, lo, pr, dt, nw, pc, fm, ad, ec, ml in zip(
            lats, lngs, prices, dates, is_new, precs, fmp, addrs, ecs, matched
        )
    ]

    grid_cells = _build_grid_cells(df)
    print(f"Prepared {len(points):,} points and {len(grid_cells):,} median-price grid cells")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Dublin Property Price Map (2024–2025)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #0b0f17; color: #e2e8f0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  #map {{ width: 100%; height: 100%; }}

  .panel {{
    position: absolute; top: 12px; left: 12px; z-index: 1000;
    width: 315px; max-height: calc(100vh - 24px); overflow-y: auto;
    background: rgba(15, 23, 42, 0.93); backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 12px;
    padding: 14px; box-shadow: 0 12px 32px rgba(0,0,0,0.45);
    font-size: 12.5px;
  }}
  .panel h1 {{ font-size: 15px; font-weight: 700; color: #f8fafc; margin-bottom: 2px; }}
  .panel .sub {{ font-size: 11px; color: #94a3b8; margin-bottom: 10px; }}
  .stats-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px; }}
  .stat-box {{ background: rgba(30, 41, 59, 0.8); border: 1px solid rgba(148,163,184,0.16); border-radius: 8px; padding: 8px 10px; }}
  .stat-box .lbl {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; }}
  .stat-box .val {{ font-size: 16px; font-weight: 700; color: #f8fafc; font-variant-numeric: tabular-nums; margin-top: 1px; }}

  .section {{ margin-bottom: 10px; }}
  .section label.hdr {{ display: block; font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; margin-bottom: 4px; }}
  .btn-group {{ display: flex; gap: 4px; flex-wrap: wrap; }}
  .btn {{
    flex: 1; min-width: 60px; padding: 5px 7px; border-radius: 6px;
    border: 1px solid rgba(148,163,184,0.22); background: rgba(30,41,59,0.7);
    color: #cbd5e1; font-size: 11.5px; cursor: pointer; text-align: center;
    transition: all 0.12s;
  }}
  .btn:hover {{ background: rgba(51,65,85,0.9); color: #fff; }}
  .btn.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }}

  .inputs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  input[type="text"], input[type="number"], select {{
    width: 100%; padding: 6px 8px; border-radius: 6px;
    border: 1px solid rgba(148,163,184,0.24); background: rgba(15,23,42,0.9);
    color: #f1f5f9; font-size: 12px;
  }}
  .check-row {{ display: flex; align-items: center; gap: 7px; margin-top: 6px; color: #cbd5e1; font-size: 12px; cursor: pointer; }}

  .legend {{
    position: absolute; bottom: 18px; right: 12px; z-index: 1000;
    background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(8px);
    border: 1px solid rgba(148,163,184,0.22); border-radius: 10px;
    padding: 10px 12px; font-size: 11.5px; box-shadow: 0 8px 24px rgba(0,0,0,0.4);
  }}
  .legend-title {{ font-weight: 600; color: #f8fafc; margin-bottom: 6px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .leg-item {{ display: flex; align-items: center; gap: 7px; margin: 3px 0; color: #cbd5e1; }}
  .swatch {{ width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.25); }}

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
  <h1>Dublin Property Sales Map</h1>
  <div class="sub">2024–2025 PPR · ECAF + OpenStreetMap local geocoding</div>

  <div class="stats-row">
    <div class="stat-box">
      <div class="lbl">Matching Sales</div>
      <div class="val" id="stat-count">—</div>
    </div>
    <div class="stat-box">
      <div class="lbl">Median Price</div>
      <div class="val" id="stat-median">—</div>
    </div>
  </div>

  <div class="section">
    <label class="hdr">Layer Mode</label>
    <div class="btn-group" id="layer-btns">
      <button class="btn active" data-layer="dots">Dots</button>
      <button class="btn" data-layer="grid">Area Grid</button>
      <button class="btn" data-layer="both">Both</button>
    </div>
  </div>

  <div class="section">
    <label class="hdr">Search Street / Area / Eircode</label>
    <input type="text" id="search-input" placeholder="e.g. Ranelagh, D04, Malahide, Cabra..." />
  </div>

  <div class="section">
    <label class="hdr">Year &amp; Property Type</label>
    <div class="inputs">
      <select id="year-select">
        <option value="all">All (2024–25)</option>
        <option value="2025">2025 only</option>
        <option value="2024">2024 only</option>
      </select>
      <select id="type-select">
        <option value="all">All Types</option>
        <option value="0">Second-Hand</option>
        <option value="1">New Build</option>
      </select>
    </div>
  </div>

  <div class="section">
    <label class="hdr">Price Range (€)</label>
    <div class="inputs">
      <input type="number" id="price-min" placeholder="Min (e.g. 200000)" step="25000" />
      <input type="number" id="price-max" placeholder="Max (e.g. 1000000)" step="25000" />
    </div>
  </div>

  <div class="section">
    <label class="hdr">Geocoding Precision</label>
    <select id="prec-select">
      <option value="6" selected>Street / Estate / Rooftop (94.9%)</option>
      <option value="3">Rooftop / Near-Rooftop only (48.0%)</option>
      <option value="8">All Matched (98.5%)</option>
    </select>
    <label class="check-row">
      <input type="checkbox" id="fmp-only" checked />
      Full market price sales only
    </label>
  </div>

  <div class="section">
    <label class="hdr">Jump to Area</label>
    <div class="btn-group" style="margin-bottom: 4px;">
      <button class="btn" onclick="jumpTo(53.35, -6.26, 11)">All Dublin</button>
      <button class="btn" onclick="jumpTo(53.348, -6.260, 14)">City Centre</button>
      <button class="btn" onclick="jumpTo(53.324, -6.245, 14)">D4 / D6</button>
    </div>
    <div class="btn-group">
      <button class="btn" onclick="jumpTo(53.285, -6.145, 13)">Blackrock / Dalkey</button>
      <button class="btn" onclick="jumpTo(53.455, -6.185, 13)">Swords / Malahide</button>
      <button class="btn" onclick="jumpTo(53.368, -6.415, 13)">Lucan / D15</button>
    </div>
  </div>

  <div class="section" style="margin-bottom:0;">
    <label class="hdr">Basemap</label>
    <div class="btn-group" id="basemap-btns">
      <button class="btn active" data-bm="dark">Dark</button>
      <button class="btn" data-bm="light">Light</button>
      <button class="btn" data-bm="streets">Streets</button>
    </div>
  </div>
</div>

<div class="legend">
  <div class="legend-title">Sale Price (€)</div>
  <div class="leg-item"><span class="swatch" style="background:#22c55e;"></span>&lt; €300k</div>
  <div class="leg-item"><span class="swatch" style="background:#06b6d4;"></span>€300k – €450k</div>
  <div class="leg-item"><span class="swatch" style="background:#facc15;"></span>€450k – €650k</div>
  <div class="leg-item"><span class="swatch" style="background:#f97316;"></span>€650k – €1.0M</div>
  <div class="leg-item"><span class="swatch" style="background:#ec4899;"></span>€1.0M+</div>
</div>

<script>
const PRECISION_LABELS = {json.dumps(PRECISION_LABELS)};
const SALES = {json.dumps(points, separators=(",", ":"))};
const GRID_CELLS = {json.dumps(grid_cells, separators=(",", ":"))};

function priceColor(p) {{
  if (p < 300000) return '#22c55e';
  if (p < 450000) return '#06b6d4';
  if (p < 650000) return '#facc15';
  if (p < 1000000) return '#f97316';
  return '#ec4899';
}}

function fmtEuro(v) {{
  return '€' + Math.round(v).toLocaleString('en-IE');
}}

function fmtShort(v) {{
  if (v >= 1000000) return '€' + (v / 1000000).toFixed(2) + 'M';
  return '€' + Math.round(v / 1000) + 'k';
}}

const map = L.map('map', {{
  center: [53.345, -6.255],
  zoom: 12,
  preferCanvas: true,
}});

const basemaps = {{
  dark: L.layerGroup([
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      attribution: '&copy; Esri', maxZoom: 16,
    }}),
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 16, opacity: 0.85,
    }}),
  ]),
  light: L.layerGroup([
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      attribution: '&copy; Esri', maxZoom: 16,
    }}),
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
      maxZoom: 16, opacity: 0.85,
    }}),
  ]),
  streets: L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
    attribution: '&copy; Esri', maxNativeZoom: 18, maxZoom: 19,
  }}),
}};
let activeBasemap = basemaps.dark.addTo(map);

const canvasRenderer = L.canvas({{ padding: 0.5 }});
const dotsLayer = L.layerGroup().addTo(map);
const gridLayer = L.layerGroup();
let layerMode = 'dots';

// Pre-build grid cells layer
GRID_CELLS.forEach(c => {{
  const [lat0, lng0, lat1, lng1, med, n] = c;
  const rect = L.rectangle([[lat0, lng0], [lat1, lng1]], {{
    renderer: canvasRenderer,
    color: '#0b0f17',
    weight: 0.6,
    fillColor: priceColor(med),
    fillOpacity: 0.52,
  }});
  rect.bindPopup(
    `<div class="pop-price">${{fmtEuro(med)}}</div>` +
    `<div class="pop-addr">Area Cell Median (~600m)</div>` +
    `<div class="pop-meta"><b>Full-market sales:</b> ${{n}}</div>`
  );
  rect.addTo(gridLayer);
}});

function jumpTo(lat, lng, zoom) {{
  map.setView([lat, lng], zoom, {{ animate: true }});
}}

function render() {{
  const q = document.getElementById('search-input').value.trim().toUpperCase();
  const yr = document.getElementById('year-select').value;
  const tp = document.getElementById('type-select').value;
  const pMin = parseFloat(document.getElementById('price-min').value);
  const pMax = parseFloat(document.getElementById('price-max').value);
  const maxPrec = parseInt(document.getElementById('prec-select').value, 10);
  const fmpOnly = document.getElementById('fmp-only').checked;

  dotsLayer.clearLayers();
  const prices = [];
  const z = map.getZoom();
  const radius = z >= 15 ? 5.5 : z >= 13 ? 3.8 : 2.6;

  let firstHit = null;

  for (let i = 0; i < SALES.length; i++) {{
    const s = SALES[i];
    if (s[5] > maxPrec) continue;
    if (fmpOnly && s[6] !== 1) continue;
    if (yr !== 'all' && !s[3].startsWith(yr)) continue;
    if (tp !== 'all' && String(s[4]) !== tp) continue;
    if (!Number.isNaN(pMin) && s[2] < pMin) continue;
    if (!Number.isNaN(pMax) && s[2] > pMax) continue;
    if (q && !s[7].toUpperCase().includes(q) && !s[8].toUpperCase().includes(q) && !s[9].toUpperCase().includes(q)) continue;

    prices.push(s[2]);
    if (!firstHit) firstHit = [s[0], s[1]];

    if (layerMode === 'dots' || layerMode === 'both') {{
      const m = L.circleMarker([s[0], s[1]], {{
        renderer: canvasRenderer,
        radius,
        fillColor: priceColor(s[2]),
        color: '#0b0f17',
        weight: z >= 15 ? 0.8 : 0.3,
        fillOpacity: 0.78,
      }});
      m.bindPopup(() => (
        `<div class="pop-price">${{fmtEuro(s[2])}}</div>` +
        `<div class="pop-addr">${{s[7]}}</div>` +
        `<div class="pop-meta">` +
        `<b>Date:</b> ${{s[3]}} · <b>Type:</b> ${{s[4] === 1 ? 'New Build' : 'Second-Hand'}}<br/>` +
        (s[8] ? `<b>Eircode:</b> ${{s[8]}}<br/>` : '') +
        `<b>Geo match:</b> <span class="pill">${{PRECISION_LABELS[s[5]]}}</span> ${{s[9]}}` +
        `</div>`
      ));
      dotsLayer.addLayer(m);
    }}
  }}

  if (layerMode === 'grid' || layerMode === 'both') {{
    if (!map.hasLayer(gridLayer)) gridLayer.addTo(map);
  }} else {{
    if (map.hasLayer(gridLayer)) map.removeLayer(gridLayer);
  }}

  document.getElementById('stat-count').textContent = prices.length.toLocaleString('en-IE');
  if (prices.length > 0) {{
    prices.sort((a, b) => a - b);
    const med = prices[Math.floor(prices.length / 2)];
    document.getElementById('stat-median').textContent = fmtShort(med);
  }} else {{
    document.getElementById('stat-median').textContent = '—';
  }}

  if (q.length >= 3 && firstHit && prices.length > 0 && prices.length <= 2000) {{
    map.setView(firstHit, Math.max(map.getZoom(), 14));
  }}
}}

// Layer buttons
document.querySelectorAll('#layer-btns .btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#layer-btns .btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    layerMode = btn.dataset.layer;
    render();
  }});
}});

// Basemap buttons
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
  searchTimer = setTimeout(render, 220);
}});
['year-select', 'type-select', 'price-min', 'price-max', 'prec-select', 'fmp-only'].forEach(id => {{
  document.getElementById(id).addEventListener('change', render);
}});

render();
</script>
</body>
</html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved interactive Dublin map: {out_path} ({size_mb:.2f} MB)")
    return out_path


if __name__ == "__main__":
    build_interactive_map()
