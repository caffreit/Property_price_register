"""Render museum-grade A2 shaded-relief posters of Irish Property Prices (relief-maps frost/alabaster style).

Composites geocoded Irish Property Price Register data (2010-2025) onto the 30m Copernicus DEM
alabaster shaded-relief base from /home/ivan/Projects/relief-maps (A2 portrait 4961x7016, ITM EPSG:2157),
using Tailte Eireann's 3,420 Electoral Divisions + empirical-Bayes Gaussian spatial smoothing +
GHSL 2025 dasymetric breathing + Northern Ireland in pure sculpted neutral alabaster.

Modes:
  --mode prices   2024-2025 residential median prices across Republic of Ireland
  --mode change   10-year relative price surge (2014-2015 -> 2024-2025)
  --mode both     Render both A2 posters and 1400px previews
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import resource
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import get_data_path
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont
from pyproj import CRS, Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_closing, binary_dilation, gaussian_filter, label as cc_label, uniform_filter
import shapely
from shapely import make_valid, transform as shp_transform
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

PROJECT_ROOT = Path(__file__).parent.parent
RELIEF_ROOT = Path("/home/ivan/Projects/relief-maps")
PPR_GEOCODED = PROJECT_ROOT / "geo_cache" / "ppr_all_geocoded.parquet"
PLOTS_DIR = PROJECT_ROOT / "plots"

VALID_PRECISIONS = {
    "rooftop_eircode",
    "rooftop_address",
    "street_interpolated",
    "rooftop_building",
    "street_exact",
    "estate_or_place",
    "street_fuzzy",
    "townland_centroid",
    "locality_centroid",
}

ALABASTER_STOPS = [
    (0.00, "#5c5954"),
    (0.24, "#85817a"),
    (0.48, "#b2aea6"),
    (0.72, "#d8d5ce"),
    (0.88, "#eae8e2"),
    (1.00, "#f8f7f3"),
]

# Editorial zero-mud sequential ramp for 2024-2025 property prices (€150k -> €850k+, log-scaled)
PRICE_STOPS = [
    (0.00, "#ede7d8"),  # €150k  Warm Limestone Ivory
    (0.20, "#bdd8cc"),  # €215k  Pale Sea-Sage
    (0.40, "#57a8a2"),  # €305k  Coastal Teal
    (0.60, "#1d6d87"),  # €430k  Deep Atlantic Teal
    (0.78, "#413d87"),  # €590k  Royal Indigo
    (0.91, "#872368"),  # €740k  Imperial Plum
    (1.00, "#b81d46"),  # €850k+ Deep Carmine-Rose
]

# Editorial diverging-around-median ramp for 10-year % change (+45% -> +180%+)
CHANGE_STOPS = [
    (0.00, "#1f5a75"),  # +45%   Cool Atlantic Slate-Teal (lowest relative growth)
    (0.24, "#67aeb0"),  # +78%   Soft Sea-Teal
    (0.48, "#efe9dc"),  # +110%  Warm Ivory (~national doubling)
    (0.70, "#e6944e"),  # +140%  Warm Amber-Copper
    (0.88, "#c7452c"),  # +164%  Burnt Terracotta
    (1.00, "#8f1922"),  # +180%+ Deep Crimson-Rust
]


def hex_rgb01(h: str) -> np.ndarray:
    r, g, b = ImageColor.getrgb(h)
    return np.array([r / 255.0, g / 255.0, b / 255.0], dtype=np.float32)


def eval_ramp(t: np.ndarray, stops) -> np.ndarray:
    pos = np.array([p for p, _ in stops], dtype=np.float32)
    cols = np.stack([hex_rgb01(c) for _, c in stops], axis=0)
    tf = np.clip(t.ravel(), 0.0, 1.0)
    out = np.empty((tf.size, 3), dtype=np.float32)
    for k in range(3):
        out[:, k] = np.interp(tf, pos, cols[:, k])
    return out.reshape(t.shape + (3,))


def frost_to_alabaster(s_rgb01: np.ndarray, la: np.ndarray):
    light = s_rgb01[..., 0] * 0.213 + s_rgb01[..., 1] * 0.715 + s_rgb01[..., 2] * 0.072
    l_map = np.clip(light * 0.94 + 0.06, 0.0, 1.0)
    alab = eval_ramp(l_map, ALABASTER_STOPS)
    out = s_rgb01 * (1.0 - la[..., None]) + alab * la[..., None]
    return out, light


def detect_flat_lakes(original: np.ndarray, land_alpha_u8: np.ndarray) -> np.ndarray:
    orig2 = original[::2, ::2].astype(np.float32)
    land2 = land_alpha_u8[::2, ::2] > 2
    gray2 = orig2 @ np.array([0.213, 0.715, 0.072], dtype=np.float32)
    mean = uniform_filter(gray2, size=3)
    std = np.sqrt(np.maximum(uniform_filter(gray2 ** 2, size=3) - mean ** 2, 0.0))
    flat2 = land2 & (std < 1.3) & (gray2 > 140.0)
    lab, _ = cc_label(flat2)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep2 = np.isin(lab, np.where(sizes >= 150)[0])
    keep2 = binary_closing(binary_dilation(keep2, iterations=1), iterations=2) & land2
    H, W = original.shape[:2]
    lakes = np.array(
        Image.fromarray(keep2.astype(np.uint8) * 255).resize((W, H), Image.Resampling.NEAREST)
    ) > 127
    return lakes & (land_alpha_u8 > 2)


def extract_lines(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "LineString":
        arr = np.asarray(geom.coords)
        if len(arr) >= 2:
            yield arr[:, :2]
    elif geom.geom_type in ("MultiLineString", "GeometryCollection"):
        for part in geom.geoms:
            yield from extract_lines(part)
    elif geom.geom_type == "Polygon":
        yield np.asarray(geom.exterior.coords)[:, :2]
        for ring in geom.interiors:
            yield np.asarray(ring.coords)[:, :2]
    elif geom.geom_type == "MultiPolygon":
        for poly in geom.geoms:
            yield from extract_lines(poly)


def draw_halo_text(draw, pos, text, font, fill, halo=(244, 243, 239), r=4, align="left", spacing=8):
    x, y = pos
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + 1 and (dx or dy):
                draw.multiline_text((x + dx, y + dy), text, fill=halo, font=font, align=align, spacing=spacing)
    draw.multiline_text((x, y), text, fill=fill, font=font, align=align, spacing=spacing)


def load_ppr_itm(to_proj: Transformer, y_min: int, y_max: int) -> pd.DataFrame:
    df = pd.read_parquet(
        PPR_GEOCODED,
        columns=["year", "County", "Price", "Not Full Market Price", "lat", "lng", "geo_precision"],
    )
    sub = df[
        (df["year"] >= y_min)
        & (df["year"] <= y_max)
        & df["lat"].notna()
        & df["lng"].notna()
        & df["geo_precision"].isin(VALID_PRECISIONS)
        & (df["Not Full Market Price"] == "No")
        & (df["Price"] >= 25_000)
        & (df["Price"] <= 5_000_000)
    ].copy()
    x, y = to_proj.transform(sub["lng"].to_numpy(), sub["lat"].to_numpy())
    sub["x_itm"] = x
    sub["y_itm"] = y
    return sub


def build_smoothed_itm_log_price(
    sub: pd.DataFrame,
    left: float,
    top: float,
    px2: float,
    H2: int,
    W2: int,
    sigma_fine_m: float = 3200.0,
    sigma_coarse_m: float = 9500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build multi-scale Gaussian kernel log10(Price) surface on the half-res ITM grid."""
    x_edges = left + np.arange(W2 + 1, dtype=np.float64) * px2
    # y goes top -> bottom in image coords
    y_bot = top - H2 * px2
    y_edges = y_bot + np.arange(H2 + 1, dtype=np.float64) * px2

    log_p = np.log10(np.clip(sub["Price"].to_numpy(), 45_000.0, 2_200_000.0))
    cnt, _, _ = np.histogram2d(sub["y_itm"].to_numpy(), sub["x_itm"].to_numpy(), bins=[y_edges, x_edges])
    wsum, _, _ = np.histogram2d(sub["y_itm"].to_numpy(), sub["x_itm"].to_numpy(), bins=[y_edges, x_edges], weights=log_p)
    # Flip vertically so row 0 = top
    cnt = cnt[::-1, :].astype(np.float32)
    wsum = wsum[::-1, :].astype(np.float32)

    sf = sigma_fine_m / px2
    sc_sig = sigma_coarse_m / px2

    cf = gaussian_filter(cnt, sigma=sf, mode="constant", cval=0.0)
    wf = gaussian_filter(wsum, sigma=sf, mode="constant", cval=0.0)
    cc = gaussian_filter(cnt, sigma=sc_sig, mode="constant", cval=0.0)
    wc = gaussian_filter(wsum, sigma=sc_sig, mode="constant", cval=0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        fine_val = np.where(cf > 1e-4, wf / cf, np.nan)
        coarse_val = np.where(cc > 1e-5, wc / cc, np.nan)

    # Smoothly blend fine kernel where dense into coarse kernel in sparse rural areas
    w_fine = np.clip(cf / (cf + 0.015), 0.0, 1.0)
    blended = np.where(np.isnan(fine_val), coarse_val, w_fine * fine_val + (1.0 - w_fine) * np.nan_to_num(coarse_val, nan=fine_val))
    return blended.astype(np.float32), cc.astype(np.float32)


def build_ed_blended_log_price(
    sub: pd.DataFrame,
    ed_geoms: list,
    ed_names: list[str],
    tr2,
    left: float,
    top: float,
    px2: float,
    H2: int,
    W2: int,
    shrink_k: float = 8.0,
) -> tuple[np.ndarray, dict]:
    """
    Combine Electoral Division log-median prices with the multi-scale ITM kernel surface
    via empirical-Bayes shrinkage: weight = n_ed / (n_ed + shrink_k).
    Urban/town EDs get crisp polygon medians; sparse rural EDs blend smoothly without speckles.
    """
    smooth_log, _ = build_smoothed_itm_log_price(sub, left, top, px2, H2, W2)

    # Spatial join sales -> Electoral Divisions
    pts = shapely.points(sub["x_itm"].to_numpy(), sub["y_itm"].to_numpy())
    tree = STRtree(ed_geoms)
    pt_idx, ed_idx = tree.query(pts, predicate="intersects")

    ed_prices = pd.DataFrame({
        "ed_i": ed_idx,
        "Price": sub["Price"].to_numpy()[pt_idx],
    })
    ed_agg = ed_prices.groupby("ed_i")["Price"].agg(n="size", med="median")

    # Compute pixel centroids of EDs to look up local smooth prior
    shapes_ed_val = []
    shapes_ed_w = []
    ed_stats = {}
    for i, geom in enumerate(ed_geoms):
        if i in ed_agg.index:
            n = int(ed_agg.loc[i, "n"])
            med = float(ed_agg.loc[i, "med"])
            ed_stats[i] = (ed_names[i], n, med)
            w = n / (n + shrink_k)
            shapes_ed_val.append((geom, math.log10(max(45_000.0, min(2_200_000.0, med)))))
            shapes_ed_w.append((geom, float(w)))

    ed_log_r = rasterize(shapes_ed_val, out_shape=(H2, W2), transform=tr2, fill=np.nan, dtype=np.float32)
    ed_w_r = rasterize(shapes_ed_w, out_shape=(H2, W2), transform=tr2, fill=0.0, dtype=np.float32)

    valid_ed = ~np.isnan(ed_log_r)
    combined = np.where(
        valid_ed,
        ed_w_r * ed_log_r + (1.0 - ed_w_r) * np.where(np.isnan(smooth_log), ed_log_r, smooth_log),
        smooth_log,
    ).astype(np.float32)

    # Fill any tiny edge NaNs with overall median
    fallback_med = float(np.log10(sub["Price"].median()))
    combined = np.where(np.isnan(combined), fallback_med, combined)
    return combined, ed_stats


def render_price_legend_card(stats: dict, width_px: int = 1720, height_px: int = 735) -> Image.Image:
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#e9eaea")

    # 1) Top: Crisp Horizontal Log-Price Colorbar
    ax_cb = fig.add_axes([0.035, 0.59, 0.93, 0.37])
    ax_cb.set_facecolor("#e9eaea")
    ax_cb.set_xlim(0.0, 1.0)
    ax_cb.set_ylim(0.0, 2.55)
    ax_cb.axis("off")

    ax_cb.text(
        0.0, 2.34,
        "Median residential sale price, 2024–2025 (full-market PPR sales across 3,420 EDs):",
        fontsize=17.4, fontweight="bold", color="#202c32", va="center", ha="left",
    )
    ax_cb.text(0.0, 1.82, "◀  MORE AFFORDABLE", fontsize=16.0, fontweight="bold", color="#5a655e", va="center", ha="left")
    ax_cb.text(0.50, 1.82, "€350k NATIONAL MEDIAN", fontsize=15.6, fontweight="bold", color="#1d6d87", va="center", ha="center")
    ax_cb.text(1.0, 1.82, "PEAK PRICES  ▶", fontsize=16.0, fontweight="bold", color="#9c1b44", va="center", ha="right")

    t_row = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    grad_rgb = eval_ramp(t_row, PRICE_STOPS)[None, :, :]
    y_bot, y_top = 0.86, 1.50
    ax_cb.imshow(grad_rgb, extent=[0.0, 1.0, y_bot, y_top], aspect="auto", interpolation="bilinear", zorder=2)
    ax_cb.add_patch(Rectangle((0.0, y_bot), 1.0, y_top - y_bot, facecolor="none", edgecolor="#303c42", linewidth=1.8, zorder=4))

    log_min, log_max = math.log10(150_000.0), math.log10(850_000.0)
    tick_vals = [
        (150_000, "€150k", "left"),
        (225_000, "€225k", "center"),
        (350_000, "€350k", "center"),
        (500_000, "€500k", "center"),
        (675_000, "€675k", "center"),
        (850_000, "€850k+", "right"),
    ]
    for val, lbl, ha in tick_vals:
        tx = (math.log10(val) - log_min) / (log_max - log_min)
        if 0.01 < tx < 0.99:
            ax_cb.plot([tx, tx], [y_bot - 0.08, y_bot], color="#424f56", lw=1.4, zorder=5)
        ax_cb.text(tx, y_bot - 0.20, lbl, ha=ha, va="top", fontsize=15.8, fontweight="bold", color="#243036")

    # 2) Middle: Map Context Key
    ax_k = fig.add_axes([0.035, 0.455, 0.93, 0.115])
    ax_k.set_facecolor("#e9eaea")
    ax_k.set_xlim(0, 10)
    ax_k.set_ylim(0, 1.2)
    ax_k.axis("off")
    ax_k.axhline(1.12, color="#c2c8ca", lw=1.2)

    ax_k.plot([0.05, 0.55], [0.46, 0.46], color="#4a565e", lw=1.6, alpha=0.68)
    ax_k.text(0.68, 0.46, "26-county lines", va="center", ha="left", fontsize=15.4, fontweight="bold", color="#2c383e")

    ax_k.plot([2.55, 3.12], [0.46, 0.46], color="#28333a", lw=2.2, ls=(0, (5, 3)))
    ax_k.text(3.25, 0.46, "Republic–NI border (NI neutral)", va="center", ha="left", fontsize=15.4, fontweight="bold", color="#2c383e")

    ax_k.add_patch(
        MplPolygon([[6.65, 0.24], [7.18, 0.24], [7.18, 0.68], [6.65, 0.68]],
                   closed=True, facecolor="#dddad3", edgecolor="#7c7972", linewidth=1.3)
    )
    ax_k.text(7.31, 0.46, "Unpopulated peaks & bogs", va="center", ha="left", fontsize=15.4, fontweight="bold", color="#2c383e")

    # 3) Bottom: Share of Sales & Share of Total € Value by Price Tier
    ax2 = fig.add_axes([0.035, 0.035, 0.93, 0.405])
    ax2.set_facecolor("#e9eaea")
    ax2.set_xlim(0.0, 100.0)
    ax2.set_ylim(-0.35, 3.35)
    ax2.axis("off")
    ax2.axhline(3.28, color="#c2c8ca", lw=1.2)

    ax2.text(
        0.0, 2.95,
        f"Republic of Ireland (2024–2025):  {stats['n_sales']:,} full-market sales  ·  "
        f"Median €{stats['median']/1000:.0f}k  ·  Total €{stats['total_bn']:.1f}B",
        fontsize=17.4, fontweight="bold", color="#1c2a30", va="center", ha="left",
    )

    bar_x0 = 15.8
    bar_span = 100.0 - bar_x0
    rows = [
        (2.04, "Sales", [
            (stats["s_u250"], "#bdd8cc", f"<€250k ({stats['s_u250']:.0f}%)", "#1c3332"),
            (stats["s_250_450"], "#469aa0", f"€250k–€450k ({stats['s_250_450']:.0f}%)", "#ffffff"),
            (stats["s_450_750"], "#3d468a", f"€450k–€750k ({stats['s_450_750']:.0f}%)", "#ffffff"),
            (stats["s_o750"], "#a41e4d", f"€750k+ ({stats['s_o750']:.0f}%)", "#ffffff"),
        ]),
        (1.06, "€ Value", [
            (stats["v_u250"], "#bdd8cc", f"{stats['v_u250']:.0f}%", "#1c3332"),
            (stats["v_250_450"], "#469aa0", f"€250k–€450k ({stats['v_250_450']:.0f}%)", "#ffffff"),
            (stats["v_450_750"], "#3d468a", f"€450k–€750k ({stats['v_450_750']:.0f}%)", "#ffffff"),
            (stats["v_o750"], "#a41e4d", f"€750k+ ({stats['v_o750']:.0f}%)", "#ffffff"),
        ]),
    ]
    for yb, row_lbl, segs in rows:
        ax2.text(0.0, yb, row_lbl, va="center", ha="left", fontsize=16.6, fontweight="bold", color="#2a383e")
        lx = bar_x0
        for pct_w, col, lbl, tc in segs:
            w_draw = pct_w / 100.0 * bar_span
            if w_draw <= 0.1:
                continue
            ax2.barh([yb], [w_draw], left=lx, height=0.66, color=col, edgecolor="#2c383d", linewidth=1.2)
            if pct_w >= 17.5:
                ax2.text(lx + w_draw / 2.0, yb, lbl, va="center", ha="center", fontsize=14.6, fontweight="bold", color=tc)
            elif pct_w >= 7.0:
                ax2.text(lx + w_draw / 2.0, yb, f"{pct_w:.0f}%", va="center", ha="center", fontsize=14.2, fontweight="bold", color=tc)
            lx += w_draw

    ax2.text(
        0.0, 0.16,
        f"Highest counties: {stats['top_counties']}   |   Lowest counties: {stats['bot_counties']}",
        fontsize=14.2, fontweight="bold", color="#24343c", va="center", ha="left",
    )

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).copy()
    plt.close(fig)
    return Image.fromarray(rgba, mode="RGBA")


def render_change_legend_card(stats: dict, width_px: int = 1720, height_px: int = 735) -> Image.Image:
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#e9eaea")

    ax_cb = fig.add_axes([0.035, 0.59, 0.93, 0.37])
    ax_cb.set_facecolor("#e9eaea")
    ax_cb.set_xlim(0.0, 1.0)
    ax_cb.set_ylim(0.0, 2.55)
    ax_cb.axis("off")

    ax_cb.text(
        0.0, 2.34,
        "10-year change in residential sale prices, 2014–2015 → 2024–2025 (% gain):",
        fontsize=17.4, fontweight="bold", color="#202c32", va="center", ha="left",
    )
    ax_cb.text(0.0, 1.82, "◀  SLOWER RELATIVE GAIN", fontsize=15.8, fontweight="bold", color="#1f5a75", va="center", ha="left")
    ax_cb.text(0.48, 1.82, "+110% (~2.1×)", fontsize=15.6, fontweight="bold", color="#5a605e", va="center", ha="center")
    ax_cb.text(1.0, 1.82, "STEEPEST CATCH-UP SURGE  ▶", fontsize=15.8, fontweight="bold", color="#8f1922", va="center", ha="right")

    t_row = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    grad_rgb = eval_ramp(t_row, CHANGE_STOPS)[None, :, :]
    y_bot, y_top = 0.86, 1.50
    ax_cb.imshow(grad_rgb, extent=[0.0, 1.0, y_bot, y_top], aspect="auto", interpolation="bilinear", zorder=2)
    ax_cb.add_patch(Rectangle((0.0, y_bot), 1.0, y_top - y_bot, facecolor="none", edgecolor="#303c42", linewidth=1.8, zorder=4))

    for val, lbl, ha in [
        (45, "+45%", "left"),
        (75, "+75%", "center"),
        (110, "+110%", "center"),
        (145, "+145%", "center"),
        (180, "+180%+", "right"),
    ]:
        tx = (val - 45.0) / (180.0 - 45.0)
        if 0.01 < tx < 0.99:
            ax_cb.plot([tx, tx], [y_bot - 0.08, y_bot], color="#424f56", lw=1.4, zorder=5)
        ax_cb.text(tx, y_bot - 0.20, lbl, ha=ha, va="top", fontsize=15.8, fontweight="bold", color="#243036")

    ax_k = fig.add_axes([0.035, 0.455, 0.93, 0.115])
    ax_k.set_facecolor("#e9eaea")
    ax_k.set_xlim(0, 10)
    ax_k.set_ylim(0, 1.2)
    ax_k.axis("off")
    ax_k.axhline(1.12, color="#c2c8ca", lw=1.2)

    ax_k.plot([0.05, 0.55], [0.46, 0.46], color="#4a565e", lw=1.6, alpha=0.68)
    ax_k.text(0.68, 0.46, "26-county lines", va="center", ha="left", fontsize=15.4, fontweight="bold", color="#2c383e")
    ax_k.plot([2.55, 3.12], [0.46, 0.46], color="#28333a", lw=2.2, ls=(0, (5, 3)))
    ax_k.text(3.25, 0.46, "Republic–NI border (NI neutral)", va="center", ha="left", fontsize=15.4, fontweight="bold", color="#2c383e")
    ax_k.add_patch(
        MplPolygon([[6.65, 0.24], [7.18, 0.24], [7.18, 0.68], [6.65, 0.68]],
                   closed=True, facecolor="#dddad3", edgecolor="#7c7972", linewidth=1.3)
    )
    ax_k.text(7.31, 0.46, "Unpopulated peaks & bogs", va="center", ha="left", fontsize=15.4, fontweight="bold", color="#2c383e")

    ax2 = fig.add_axes([0.035, 0.035, 0.93, 0.405])
    ax2.set_facecolor("#e9eaea")
    ax2.set_xlim(0.0, 100.0)
    ax2.set_ylim(-0.35, 3.35)
    ax2.axis("off")
    ax2.axhline(3.28, color="#c2c8ca", lw=1.2)

    ax2.text(
        0.0, 2.95,
        f"National median:  €{stats['med_old']/1000:.0f}k (2014–15) → €{stats['med_new']/1000:.0f}k (2024–25)  "
        f"(+{stats['nat_pct']:.0f}%, +€{(stats['med_new']-stats['med_old'])/1000:.0f}k)",
        fontsize=17.4, fontweight="bold", color="#1c2a30", va="center", ha="left",
    )

    bar_x0 = 15.8
    bar_span = 100.0 - bar_x0
    rows = [
        (2.04, "26 Counties", [
            (stats["c_under100"], "#4d919c", f"<+100% ({stats['c_under100']:.0f}%)", "#ffffff"),
            (stats["c_100_135"], "#e89c58", f"+100–135% ({stats['c_100_135']:.0f}%)", "#2a1b10"),
            (stats["c_over135"], "#a62427", f">+135% ({stats['c_over135']:.0f}%)", "#ffffff"),
        ]),
        (1.06, "2024–25 Sales", [
            (stats["s_under100"], "#4d919c", f"Dublin & slower % ({stats['s_under100']:.0f}%)", "#ffffff"),
            (stats["s_100_135"], "#e89c58", f"+100–135% ({stats['s_100_135']:.0f}%)", "#2a1b10"),
            (stats["s_over135"], "#a62427", f">+135% ({stats['s_over135']:.0f}%)", "#ffffff"),
        ]),
    ]
    for yb, row_lbl, segs in rows:
        ax2.text(0.0, yb, row_lbl, va="center", ha="left", fontsize=16.0, fontweight="bold", color="#2a383e")
        lx = bar_x0
        for pct_w, col, lbl, tc in segs:
            w_draw = pct_w / 100.0 * bar_span
            if w_draw <= 0.1:
                continue
            ax2.barh([yb], [w_draw], left=lx, height=0.66, color=col, edgecolor="#2c383d", linewidth=1.2)
            if pct_w >= 18.0:
                ax2.text(lx + w_draw / 2.0, yb, lbl, va="center", ha="center", fontsize=14.4, fontweight="bold", color=tc)
            elif pct_w >= 7.0:
                ax2.text(lx + w_draw / 2.0, yb, f"{pct_w:.0f}%", va="center", ha="center", fontsize=14.0, fontweight="bold", color=tc)
            lx += w_draw

    ax2.text(
        0.0, 0.16,
        f"Fastest counties: {stats['top_counties']}   |   Slowest %: {stats['bot_counties']}",
        fontsize=14.2, fontweight="bold", color="#24343c", va="center", ha="left",
    )

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).copy()
    plt.close(fig)
    return Image.fromarray(rgba, mode="RGBA")


def composite_and_save_poster(
    mode: str,
    t_grid2: np.ndarray,
    rep_strict2: np.ndarray,
    base_canvas_orig: np.ndarray,
    land_u8: np.ndarray,
    lakes: np.ndarray,
    occ: np.ndarray,
    ov_im: Image.Image,
    to_proj: Transformer,
    left: float,
    top: float,
    px_size: float,
    stops,
    title: str,
    subtitle: str,
    subtitle2: str,
    card_im: Image.Image,
    hotspots: list,
    out_a2: Path,
    out_prev: Path,
):
    H, W = base_canvas_orig.shape[:2]
    H2, W2 = H // 2, W // 2

    canvas = base_canvas_orig.copy()
    t_im = Image.fromarray(np.round(np.clip(t_grid2, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    rm_im = Image.fromarray(rep_strict2.astype(np.uint8) * 255, mode="L")
    c_lake = hex_rgb01("#8fb1c4")

    # Strip-by-strip compositing onto sculpted warm-alabaster 3D shaded relief
    for y0 in range(0, H, 512):
        y1 = min(H, y0 + 512)
        s = canvas[y0:y1].astype(np.float32) / 255.0
        la = land_u8[y0:y1].astype(np.float32) / 255.0
        out_s, light = frost_to_alabaster(s, la)

        crop = (0, y0 // 2, W2, min(H2, (y1 + 1) // 2))
        tr = np.asarray(t_im.crop(crop).resize((W, y1 - y0), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        rm = np.asarray(rm_im.crop(crop).resize((W, y1 - y0), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        oc = occ[y0:y1]

        col_rgb = eval_ramp(tr, stops)
        shade = (0.40 + 0.76 * light)[..., None]
        hi = (0.16 * (light ** 2.6))[..., None]
        tinted = np.clip(col_rgb * shade * (1.0 - hi) + hi, 0.0, 1.0)

        w_blend = np.clip(0.24 + 0.62 * np.power(oc, 0.65), 0.0, 0.86) * la * rm
        out_s = out_s * (1.0 - w_blend[..., None]) + tinted * w_blend[..., None]

        lk = lakes[y0:y1]
        if np.any(lk):
            tl = np.clip(c_lake * (0.46 + 0.88 * light)[..., None], 0.0, 1.0)
            out_s = np.where(lk[..., None], s * (1.0 - la[..., None]) + tl * la[..., None], out_s)

        ov_s = np.asarray(ov_im.crop(crop).resize((W, y1 - y0), Image.Resampling.LANCZOS), dtype=np.float32)
        a = ov_s[..., 3:4] / 255.0
        out_s = out_s * (1.0 - a) + (ov_s[..., :3] / 255.0) * a

        canvas[y0:y1] = np.round(np.clip(out_s, 0.0, 1.0) * 255.0).astype(np.uint8)

    del t_im, rm_im
    gc.collect()

    poster = Image.frombuffer("RGB", (W, H), canvas, "raw", "RGB", 0, 1)
    poster.readonly = 0
    draw = ImageDraw.Draw(poster)

    font_dir = Path(get_data_path()) / "fonts/ttf"
    f_title = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 116)
    f_sub = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 48)
    f_sub2 = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 34)
    f_hub = ImageFont.truetype(str(font_dir / "DejaVuSans-BoldOblique.ttf"), 35)
    f_ni = ImageFont.truetype(str(font_dir / "DejaVuSans-Oblique.ttf"), 34)
    f_cred = ImageFont.load_default(size=34)

    ink = (32, 42, 48)
    sub_ink = (64, 78, 84)
    sec_ink = (90, 104, 110)

    # Neutral NI label
    xm_ni, ym_ni = to_proj.transform(-6.48, 54.42)
    px_ni, py_ni = (xm_ni - left) / px_size, (top - ym_ni) / px_size
    ni_lbl = "Northern Ireland\n(outside Irish PPR scope)"
    bb_ni = draw.multiline_textbbox((0, 0), ni_lbl, font=f_ni, align="center", spacing=8)
    draw_halo_text(
        draw,
        (px_ni - (bb_ni[2] - bb_ni[0]) / 2.0, py_ni - (bb_ni[3] - bb_ni[1]) / 2.0),
        ni_lbl, f_ni, (72, 78, 84), halo=(244, 242, 238), r=4, align="center", spacing=8,
    )

    # Clean italic margin callouts (exact relief-maps editorial style)
    for name, lon, lat, (dx, dy), align, col in hotspots:
        xm, ym = to_proj.transform(lon, lat)
        px, py = (xm - left) / px_size, (top - ym) / px_size
        pil_align = "center" if align == "center" else align
        bb = draw.multiline_textbbox((0, 0), name, font=f_hub, align=pil_align, spacing=8)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = px + dx - tw if align == "right" else (px + dx - tw / 2.0 if align == "center" else px + dx)
        tx = max(85.0, min(W - tw - 85.0, tx))
        draw_halo_text(draw, (tx, py + dy - th / 2.0), name, f_hub, col, halo=(244, 243, 239), r=4, align=pil_align, spacing=8)

    # Title + Legend Card
    x0, y = 195, 165
    draw.text((x0, y), title, fill=ink, font=f_title)
    y += 126
    draw.text((x0, y), subtitle, fill=sub_ink, font=f_sub)
    y += 62
    draw.text((x0, y), subtitle2, fill=sec_ink, font=f_sub2)
    y += 58

    poster.paste(card_im.convert("RGB"), (x0 - 12, y))
    draw.rectangle([x0 - 12, y, x0 - 12 + card_im.width - 1, y + card_im.height - 1], outline=(168, 174, 176), width=2)

    cred_txt = "Sales: Irish Property Price Register (2010-2025) - Geocoding: ECAF + OpenStreetMap (ODbL) - EDs: Tailte Eireann 2022 - Pop mask: GHSL 2025"
    bb = draw.textbbox((0, 0), cred_txt, font=f_cred)
    draw.text(((W - (bb[2] - bb[0])) / 2.0, int(H * 0.961)), cred_txt, fill=(98, 110, 114), font=f_cred)

    out_a2.parent.mkdir(parents=True, exist_ok=True)
    poster.save(out_a2, dpi=(300, 300), compress_level=6)
    print(f"Saved A2 poster: {out_a2}", flush=True)
    prev_w = 1400
    poster.resize((prev_w, int(round(H * prev_w / W))), Image.Resampling.LANCZOS).save(out_prev, optimize=True)
    print(f"Saved preview:   {out_prev}", flush=True)
    del poster, canvas
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Render relief-maps style A2 Irish Property Price posters")
    parser.add_argument("--mode", choices=["prices", "change", "both"], default="both")
    args = parser.parse_args()

    W, H = 4961, 7016
    H2, W2 = H // 2, W // 2
    cx, cy, sheet_h = 594_000.0, 740_000.0, 560_000.0
    sheet_w = sheet_h / math.sqrt(2.0)
    px_size = sheet_h / H
    px2 = px_size * 2.0
    left = cx - sheet_w / 2.0
    top = cy + sheet_h / 2.0
    dst_tr = from_origin(left, top, px_size, px_size)
    tr2 = from_origin(left, top, px2, px2)

    crs = CRS.from_epsg(2157)
    to_proj = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    print("Loading Copernicus 30m frost relief base (A2 4961x7016)...", flush=True)
    with Image.open(RELIEF_ROOT / "renders/ireland_frost_A2.png") as im:
        base_canvas = np.array(im.convert("RGB"), dtype=np.uint8)

    chroma = base_canvas[..., 2].astype(np.int16) - base_canvas[..., 0].astype(np.int16)
    land_u8 = np.clip((chroma - 2) * 255 // 8, 0, 255).astype(np.uint8)
    del chroma
    lakes = detect_flat_lakes(base_canvas, land_u8)
    gc.collect()

    print("Loading 3,420 Tailte Eireann Electoral Divisions (ITM)...", flush=True)
    ed_gj = json.loads((RELIEF_ROOT / "data/raw/income/tailte_ed_2022_20m.geojson").read_text())
    ed_geoms = []
    ed_names = []
    shapes_rep = []
    for f in ed_gj["features"]:
        g = shape(f["geometry"]).simplify(40.0, preserve_topology=True)
        if g.is_empty:
            continue
        ed_geoms.append(g)
        ed_names.append(str(f["properties"].get("ED_ENGLISH", "") or f["properties"].get("ENGLISH", "")))
        shapes_rep.append((g, 1))
    del ed_gj
    rep_mask2 = rasterize(shapes_rep, out_shape=(H2, W2), transform=tr2, fill=0, dtype=np.uint8)
    del shapes_rep

    print("Loading 26-county lines & Republic-NI border...", flush=True)
    tailte_gj = json.loads((RELIEF_ROOT / "data/raw/counties/tailte.geojson").read_text())
    county_geoms_itm = []
    county_px_lines = []
    for f in tailte_gj["features"]:
        g_wgs = shape(f["geometry"])
        g_itm = make_valid(
            shp_transform(g_wgs, lambda xy: np.column_stack(to_proj.transform(xy[:, 0], xy[:, 1]))).simplify(
                80.0, preserve_topology=True
            )
        )
        county_geoms_itm.append(g_itm)
        for seg in extract_lines(g_itm.boundary):
            county_px_lines.append(np.column_stack([(seg[:, 0] - left) / px_size, (top - seg[:, 1]) / px_size]))
    rep_union_itm = make_valid(unary_union(county_geoms_itm))
    del tailte_gj, county_geoms_itm

    all32_gj = json.loads((RELIEF_ROOT / "data/raw/counties/ireland.geojson").read_text())
    ni_names = {"ANTRIM", "ARMAGH", "DOWN", "FERMANAGH", "LONDONDERRY", "DERRY", "TYRONE"}
    ni_geoms_itm = []
    for f in all32_gj["features"]:
        if str(f["properties"].get("COUNTY", "")).upper() in ni_names:
            gw = shape(f["geometry"])
            ni_geoms_itm.append(
                make_valid(
                    shp_transform(gw, lambda xy: np.column_stack(to_proj.transform(xy[:, 0], xy[:, 1]))).simplify(
                        80.0, preserve_topology=True
                    )
                )
            )
    ni_union_itm = make_valid(unary_union(ni_geoms_itm))
    ni_border_geom = rep_union_itm.buffer(300.0, quad_segs=2).intersection(ni_union_itm.boundary)
    ni_border_px = [
        np.column_stack([(seg[:, 0] - left) / px_size, (top - seg[:, 1]) / px_size])
        for seg in extract_lines(ni_border_geom)
    ]
    ni_mask2 = rasterize([(ni_union_itm, 1)], out_shape=(H2, W2), transform=tr2, fill=0, dtype=np.uint8) == 1
    rep_strict2 = (rep_mask2 > 0) | (binary_dilation(rep_mask2 > 0, iterations=3) & (~ni_mask2))
    del all32_gj, ni_geoms_itm, ni_border_geom, rep_union_itm, ni_union_itm, ni_mask2, rep_mask2
    gc.collect()

    # Pre-render half-res crisp vector overlay (26 county lines + dashed NI border)
    dpi = 100
    fig = plt.figure(figsize=(W2 / dpi, H2 / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    if county_px_lines:
        ax.add_collection(LineCollection(county_px_lines, colors="#3a464e", linewidths=0.72, alpha=0.38, zorder=2))
    if ni_border_px:
        ax.add_collection(LineCollection(ni_border_px, colors="#f8f7f3", linewidths=3.0, alpha=0.78, zorder=4))
        ax.add_collection(LineCollection(ni_border_px, colors="#28333a", linewidths=1.4, linestyles=(0, (5, 3)), alpha=0.88, zorder=5))
    fig.canvas.draw()
    ov_im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).copy(), mode="RGBA")
    plt.close(fig)
    del county_px_lines, ni_border_px
    gc.collect()

    print("Loading GHSL 2025 settlement & built-up mask for dasymetric breathing...", flush=True)
    pop_dens = np.zeros((H, W), dtype=np.float32)
    built80 = np.zeros((H, W), dtype=np.float32)
    with rasterio.Env(GDAL_CACHEMAX=16):
        with rasterio.open(RELIEF_ROOT / "data/raw/population/ghsl_pop2025_ireland.tif") as src:
            raw_p = np.maximum(np.nan_to_num(src.read(1).astype(np.float32), nan=0.0), 0.0)
            n_rows = raw_p.shape[0]
            lats = src.bounds.top - (np.arange(n_rows, dtype=np.float32) + 0.5) * abs(src.transform.e)
            R_e = 6371.0088
            cell_km2 = np.maximum(
                (R_e * np.radians(abs(src.transform.e)))
                * (R_e * np.radians(abs(src.transform.a)) * np.cos(np.radians(lats))),
                0.05,
            )[:, None]
            reproject(
                source=raw_p / cell_km2,
                destination=pop_dens,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_tr,
                dst_crs=crs,
                resampling=Resampling.bilinear,
                dst_nodata=0.0,
            )
            del raw_p
        bpath = RELIEF_ROOT / "data/raw/nightlights/ireland_builtup_80m.tif"
        if bpath.exists():
            with rasterio.open(bpath) as bsrc:
                reproject(
                    source=rasterio.band(bsrc, 1),
                    destination=built80,
                    dst_transform=dst_tr,
                    dst_crs=crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=0.0,
                )

    np.nan_to_num(pop_dens, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(pop_dens, 0.0, out=pop_dens)
    pop_dens[(land_u8 <= 2) | lakes] = 0.0
    np.nan_to_num(built80, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    b_max = float(np.percentile(built80[built80 > 0], 99)) if np.any(built80 > 0) else 1.0
    occ_raw = np.clip((np.log10(pop_dens + 1.0) - 0.08) / (1.25 - 0.08), 0.0, 1.0)
    occ = np.clip(np.maximum(occ_raw, np.clip(built80 / max(b_max, 1e-3), 0.0, 1.0) * 0.85), 0.0, 1.0)
    del pop_dens, built80, occ_raw
    gc.collect()

    # Load 2024-2025 sales (needed for both modes)
    df_new = load_ppr_itm(to_proj, 2024, 2025)
    log_new_2, _ = build_ed_blended_log_price(df_new, ed_geoms, ed_names, tr2, left, top, px2, H2, W2, shrink_k=8.0)

    if args.mode in ("prices", "both"):
        print("\n=== Rendering Poster 1: Ireland Residential Property Prices (2024-2025) ===", flush=True)
        c_med = df_new.groupby("County")["Price"].median().sort_values(ascending=False)
        top_c = " · ".join(f"{k} €{v/1000:.0f}k" for k, v in c_med.head(3).items())
        bot_c = " · ".join(f"{k} €{v/1000:.0f}k" for k, v in c_med.tail(3).iloc[::-1].items())
        p = df_new["Price"].to_numpy()
        tot_v = float(p.sum())
        price_stats = {
            "n_sales": int(len(df_new)),
            "median": float(np.median(p)),
            "total_bn": tot_v / 1e9,
            "s_u250": float((p < 250_000).mean() * 100),
            "s_250_450": float(((p >= 250_000) & (p < 450_000)).mean() * 100),
            "s_450_750": float(((p >= 450_000) & (p < 750_000)).mean() * 100),
            "s_o750": float((p >= 750_000).mean() * 100),
            "v_u250": float(p[p < 250_000].sum() / tot_v * 100),
            "v_250_450": float(p[(p >= 250_000) & (p < 450_000)].sum() / tot_v * 100),
            "v_450_750": float(p[(p >= 450_000) & (p < 750_000)].sum() / tot_v * 100),
            "v_o750": float(p[p >= 750_000].sum() / tot_v * 100),
            "top_counties": top_c,
            "bot_counties": bot_c,
        }
        log_min, log_max = math.log10(150_000.0), math.log10(850_000.0)
        t_price2 = gaussian_filter(np.clip((log_new_2 - log_min) / (log_max - log_min), 0.0, 1.0), sigma=0.45)

        card_p = render_price_legend_card(price_stats)
        hotspots_p = [
            (f"Donegal & Leitrim\nLowest Medians (€{c_med['Donegal']/1000:.0f}k · €{c_med['Leitrim']/1000:.0f}k)", -7.95, 55.44, (0, -24), "center", (52, 82, 84)),
            (f"Dublin & South Coast\n€{c_med['Dublin']/1000:.0f}k Median · D06/A94 €740k–€760k", -5.75, 53.38, (55, -10), "left", (142, 26, 74)),
            (f"Wicklow, Kildare & Meath\n€{c_med['Wicklow']/1000:.0f}k · €{c_med['Kildare']/1000:.0f}k · €{c_med['Meath']/1000:.0f}k Commuter Belt", -5.78, 52.84, (55, 0), "left", (58, 52, 126)),
            (f"Mayo & Sligo\n€{c_med['Mayo']/1000:.0f}k · €{c_med['Sligo']/1000:.0f}k · Westport Coastal Peak", -10.18, 53.88, (-24, 0), "right", (42, 74, 82)),
            (f"Galway Bay & Salthill\nCounty €{c_med['Galway']/1000:.0f}k · Urban Coast €420k+", -10.16, 53.18, (-24, 0), "right", (32, 92, 108)),
            (f"Mid-West & Clare\nLimerick €{c_med['Limerick']/1000:.0f}k · Clare €{c_med['Clare']/1000:.0f}k", -10.08, 52.50, (-26, 0), "right", (42, 74, 82)),
            (f"Kerry & West Cork\nCounty €{c_med['Kerry']/1000:.0f}k · Killarney & Dingle Peaks", -10.30, 51.56, (-16, 16), "right", (42, 74, 82)),
            (f"Cork Harbour & Kinsale\nCounty €{c_med['Cork']/1000:.0f}k · Coastal Belt €450k–€600k", -7.85, 51.56, (16, 48), "left", (58, 52, 126)),
        ]
        composite_and_save_poster(
            mode="prices",
            t_grid2=t_price2,
            rep_strict2=rep_strict2,
            base_canvas_orig=base_canvas,
            land_u8=land_u8,
            lakes=lakes,
            occ=occ,
            ov_im=ov_im,
            to_proj=to_proj,
            left=left,
            top=top,
            px_size=px_size,
            stops=PRICE_STOPS,
            title="Ireland",
            subtitle="Residential property prices",
            subtitle2="Median full-market sale prices across 26 counties, 2024–2025 · PPR × 30 m relief",
            card_im=card_p,
            hotspots=hotspots_p,
            out_a2=PLOTS_DIR / "ireland_prices_relief_A2.png",
            out_prev=PLOTS_DIR / "ireland_prices_relief_preview.png",
        )

    if args.mode in ("change", "both"):
        print("\n=== Rendering Poster 2: Ireland 10-Year Property Price Surge (2014-2015 -> 2024-2025) ===", flush=True)
        df_old = load_ppr_itm(to_proj, 2014, 2015)
        # Smooth multi-scale surfaces for stable 10-year ratios across both urban and rural Ireland
        smooth_old, _ = build_smoothed_itm_log_price(df_old, left, top, px2, H2, W2, sigma_fine_m=4800.0, sigma_coarse_m=11500.0)
        smooth_new, _ = build_smoothed_itm_log_price(df_new, left, top, px2, H2, W2, sigma_fine_m=4800.0, sigma_coarse_m=11500.0)
        pct_grid2 = (np.power(10.0, smooth_new - smooth_old) - 1.0) * 100.0
        pct_grid2 = np.nan_to_num(pct_grid2, nan=110.0)

        c_old = df_old.groupby("County")["Price"].median()
        c_new = df_new.groupby("County")["Price"].median()
        c_pct = ((c_new / c_old - 1.0) * 100.0).sort_values(ascending=False)
        top_g = " · ".join(f"{k} +{v:.0f}%" for k, v in c_pct.head(3).items())
        bot_g = " · ".join(f"{k} +{v:.0f}%" for k, v in c_pct.tail(3).iloc[::-1].items())

        c_counts = df_new["County"].value_counts()
        tot_s = float(len(df_new))
        s_u100 = float(c_counts[c_pct[c_pct < 100].index].sum() / tot_s * 100)
        s_100_135 = float(c_counts[c_pct[(c_pct >= 100) & (c_pct <= 135)].index].sum() / tot_s * 100)
        s_o135 = float(c_counts[c_pct[c_pct > 135].index].sum() / tot_s * 100)

        med_old = float(df_old["Price"].median())
        med_new = float(df_new["Price"].median())
        chg_stats = {
            "med_old": med_old,
            "med_new": med_new,
            "nat_pct": (med_new / med_old - 1.0) * 100.0,
            "c_under100": float((c_pct < 100).mean() * 100),
            "c_100_135": float(((c_pct >= 100) & (c_pct <= 135)).mean() * 100),
            "c_over135": float((c_pct > 135).mean() * 100),
            "s_under100": s_u100,
            "s_100_135": s_100_135,
            "s_over135": s_o135,
            "top_counties": top_g,
            "bot_counties": bot_g,
        }
        t_chg2 = gaussian_filter(np.clip((pct_grid2 - 45.0) / (180.0 - 45.0), 0.0, 1.0), sigma=0.5)
        card_c = render_change_legend_card(chg_stats)
        hotspots_c = [
            (f"Donegal & North-West\n+{c_pct['Donegal']:.0f}% County · Sligo +{c_pct['Sligo']:.0f}%", -7.95, 55.44, (0, -24), "center", (52, 82, 84)),
            (f"Dublin Metro\n+{c_pct['Dublin']:.0f}% (+€{(c_new['Dublin']-c_old['Dublin'])/1000:.0f}k) · West +100% vs. D4 +55%", -5.75, 53.40, (55, -10), "left", (28, 86, 108)),
            (f"Midlands & South-East Surge\nLaois +{c_pct['Laois']:.0f}% · Wexford +{c_pct['Wexford']:.0f}% · Waterford +{c_pct['Waterford']:.0f}%", -5.75, 52.78, (55, 0), "left", (142, 32, 34)),
            (f"West Coast Catch-Up\nMayo +{c_pct['Mayo']:.0f}% · Roscommon +{c_pct['Roscommon']:.0f}%", -10.18, 53.88, (-24, 0), "right", (142, 32, 34)),
            (f"Galway & Mid-West\nGalway +{c_pct['Galway']:.0f}% · Clare +{c_pct['Clare']:.0f}%", -10.16, 53.12, (-24, 0), "right", (142, 58, 28)),
            (f"Shannon & Limerick\nLimerick +{c_pct['Limerick']:.0f}% (+€{(c_new['Limerick']-c_old['Limerick'])/1000:.0f}k)", -10.08, 52.50, (-26, 0), "right", (142, 32, 34)),
            (f"Kerry & South-West\nKerry +{c_pct['Kerry']:.0f}% (+€{(c_new['Kerry']-c_old['Kerry'])/1000:.0f}k)", -10.30, 51.56, (-16, 16), "right", (142, 58, 28)),
            (f"Cork & Waterford Coast\nCork +{c_pct['Cork']:.0f}% (+€{(c_new['Cork']-c_old['Cork'])/1000:.0f}k)", -7.85, 51.56, (16, 48), "left", (142, 58, 28)),
        ]
        composite_and_save_poster(
            mode="change",
            t_grid2=t_chg2,
            rep_strict2=rep_strict2,
            base_canvas_orig=base_canvas,
            land_u8=land_u8,
            lakes=lakes,
            occ=occ,
            ov_im=ov_im,
            to_proj=to_proj,
            left=left,
            top=top,
            px_size=px_size,
            stops=CHANGE_STOPS,
            title="Ireland",
            subtitle="Ten years of rising house prices",
            subtitle2="Relative residential price surge, 2014–2015 → 2024–2025 · PPR × 30 m relief",
            card_im=card_c,
            hotspots=hotspots_c,
            out_a2=PLOTS_DIR / "ireland_10yr_price_change_relief_A2.png",
            out_prev=PLOTS_DIR / "ireland_10yr_price_change_relief_preview.png",
        )

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\nAll relief posters done! Peak RSS: {peak_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
