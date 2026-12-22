"""Generate publication-grade All-Ireland housing price maps (2024-2025 & 10-year change 2014-15 vs 2024-25)."""

from __future__ import annotations

import math
from pathlib import Path

import contextily as ctx
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import LightSource, LogNorm, Normalize
from scipy.ndimage import gaussian_filter

from .make_dublin_maps import ESRI_DARK_BASE, PLOTS_DIR, PROJECT_ROOT, _fmt_euro, latlon_to_mercator

ALL_GEOCODED = PROJECT_ROOT / "geo_cache" / "ppr_all_geocoded.parquet"
COUNTIES_PARQUET = PROJECT_ROOT / "geo_cache" / "osm_ireland" / "counties.parquet"

IRELAND_PRECISIONS = {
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

IRELAND_CITIES = [
    ("Dublin", 53.3498, -6.2603),
    ("Cork", 51.8985, -8.4756),
    ("Galway", 53.2707, -9.0568),
    ("Limerick", 52.6638, -8.6267),
    ("Waterford", 52.2593, -7.1101),
    ("Kilkenny", 52.6541, -7.2448),
    ("Sligo", 54.2766, -8.4761),
    ("Letterkenny", 54.9558, -7.7342),
    ("Killarney", 52.0599, -9.5044),
    ("Athlone", 53.4239, -7.9407),
    ("Westport", 53.8000, -9.5200),
    ("Wexford", 52.3369, -6.4633),
    ("Dundalk", 54.0000, -6.4059),
]


def _draw_county_borders(ax, counties_df: pd.DataFrame, color: str = "#94a3b8", lw: float = 0.65, alpha: float = 0.45):
    """Plot crisp simplified RoI county borders in Web Mercator."""
    for wkb in counties_df["wkb_simple"]:
        geom = shapely.from_wkb(wkb)
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        for poly in polys:
            xs, ys = poly.exterior.xy
            mx, my = latlon_to_mercator(np.asarray(ys), np.asarray(xs))
            ax.plot(mx, my, color=color, linewidth=lw, alpha=alpha, zorder=8)


def _regular_hex_gridsize(nx: int, xmin: float, xmax: float, ymin: float, ymax: float) -> tuple[int, int]:
    """Compute matplotlib hexbin (nx, ny) so hexagons are geometrically regular (1:1 aspect)."""
    ny = max(1, int(round(nx * (ymax - ymin) / (xmax - xmin) / math.sqrt(3.0))))
    return (nx, ny)


def _add_city_labels(ax, fontsize: float = 7.8):
    shadow = [pe.SimplePatchShadow(offset=(0.7, -0.7), shadow_rgbFace="#05080f", alpha=0.65), pe.Normal()]
    for name, lat, lon in IRELAND_CITIES:
        x, y = latlon_to_mercator(np.array([lat]), np.array([lon]))
        ax.scatter(x, y, s=11, color="#e8edf3", edgecolor="#0b0f17", linewidth=0.5, alpha=0.9, zorder=10)
        ax.text(
            float(x[0]), float(y[0]) + 8500, name,
            color="#e8edf3", fontsize=fontsize, fontweight="medium",
            ha="center", va="bottom", path_effects=shadow, zorder=11,
        )


def _load_ireland_period(df_all: pd.DataFrame, y_min: int, y_max: int) -> pd.DataFrame:
    sub = df_all[
        (df_all["year"] >= y_min)
        & (df_all["year"] <= y_max)
        & df_all["lat"].notna()
        & df_all["lng"].notna()
        & df_all["geo_precision"].isin(IRELAND_PRECISIONS)
        & (df_all["Not Full Market Price"] == "No")
        & (df_all["Price"] >= 25_000)
        & (df_all["Price"] <= 5_000_000)
    ].copy()
    x, y = latlon_to_mercator(sub["lat"].to_numpy(), sub["lng"].to_numpy())
    sub["mx"] = x
    sub["my"] = y
    return sub


def make_ireland_current_map(
    df_all: pd.DataFrame,
    counties_df: pd.DataFrame,
    out_path: Path = PLOTS_DIR / "ireland_2024_2025_prices.png",
) -> Path:
    df = _load_ireland_period(df_all, 2024, 2025)
    print(f"All-Ireland 2024-25 map: n={len(df):,} full-market sales (median €{df['Price'].median():,.0f})")

    xmin, ymin = latlon_to_mercator(np.array([51.38]), np.array([-10.65]))
    xmax, ymax = latlon_to_mercator(np.array([55.42]), np.array([-5.88]))
    xmin, ymin, xmax, ymax = float(xmin[0]), float(ymin[0]), float(xmax[0]), float(ymax[0])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 9.2), dpi=180,
        gridspec_kw={"wspace": 0.05},
        facecolor="#0b0f17",
    )

    norm = LogNorm(vmin=150_000, vmax=750_000)

    # Panel 1: All-Ireland Hex-Binned Median Prices
    ax1.set_facecolor("#0b0f17")
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_aspect("equal")
    ctx.add_basemap(ax1, source=ESRI_DARK_BASE, zoom=7, attribution=False)

    hb = ax1.hexbin(
        df["mx"], df["my"], C=df["Price"],
        reduce_C_function=np.median,
        gridsize=_regular_hex_gridsize(48, xmin, xmax, ymin, ymax),
        extent=(xmin, xmax, ymin, ymax),
        mincnt=3,
        cmap="inferno",
        norm=norm,
        alpha=0.86,
        edgecolors="#0b0f17",
        linewidths=0.3,
        zorder=5,
    )
    _draw_county_borders(ax1, counties_df)
    _add_city_labels(ax1, fontsize=8.0)
    ax1.set_title("Hex-Binned Median Prices (min. 3 sales/hex)", color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_axis_off()

    # Panel 2: All-Ireland Shaded Relief Price Topography
    nx, ny = 340, 420
    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)
    dx_m = (xmax - xmin) / nx
    dy_m = (ymax - ymin) / ny
    sigma_x = 11500.0 / dx_m  # ~7 km ground kernel
    sigma_y = 11500.0 / dy_m

    log_p = np.log10(np.clip(df["Price"].to_numpy(), 70_000, 1_800_000))
    cnt, _, _ = np.histogram2d(df["my"], df["mx"], bins=[y_edges, x_edges])
    s, _, _ = np.histogram2d(df["my"], df["mx"], bins=[y_edges, x_edges], weights=log_p)
    sc = gaussian_filter(cnt, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    ss = gaussian_filter(s, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)

    # Mask strictly to RoI land polygons + sales density so sea & Northern Ireland stay clean
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    # Compute lat/lon grid for RoI polygon mask
    gx_m, gy_m = np.meshgrid(xc, yc)
    lon_g = np.degrees(gx_m / 6378137.0)
    lat_g = np.degrees(2.0 * np.arctan(np.exp(gy_m / 6378137.0)) - np.pi / 2.0)
    roi_union = shapely.unary_union([shapely.from_wkb(w) for w in counties_df["wkb_simple"]])
    shapely.prepare(roi_union)
    in_roi = shapely.contains_xy(roi_union, lon_g, lat_g)

    mask = (~in_roi) | (sc < 0.012)
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth_log = np.where(mask, np.nan, ss / sc)
    smooth_price = np.power(10.0, smooth_log)

    vmin_l, vmax_l = np.log10(150_000), np.log10(750_000)
    elev = np.where(mask, vmin_l, np.clip(smooth_log, vmin_l, vmax_l))
    ls = LightSource(azdeg=315, altdeg=38)
    rgba = ls.shade(elev, cmap=plt.get_cmap("magma"), vert_exag=35.0, blend_mode="soft", vmin=vmin_l, vmax=vmax_l)
    alpha = np.where(mask, 0.0, np.clip((sc - 0.008) / 0.04, 0.25, 0.86))
    rgba[:, :, 3] = alpha

    ax2.set_facecolor("#0b0f17")
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_aspect("equal")
    ctx.add_basemap(ax2, source=ESRI_DARK_BASE, zoom=7, attribution=False)
    ax2.imshow(rgba, origin="lower", extent=(xmin, xmax, ymin, ymax), interpolation="bilinear", zorder=5)

    cs = ax2.contour(xc, yc, smooth_price, levels=[220_000, 300_000, 420_000, 600_000], colors="#f8fafc", linewidths=0.8, alpha=0.55, zorder=7)
    cl = ax2.clabel(cs, inline=True, fmt=lambda v: _fmt_euro(v), fontsize=7.8, colors="#f8fafc")
    for t in cl:
        t.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#0b0f17", alpha=0.88)])
    _draw_county_borders(ax2, counties_df, alpha=0.55)
    _add_city_labels(ax2, fontsize=8.0)
    ax2.set_title("Shaded Relief Price Topography (~7 km kernel)", color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)
    ax2.set_axis_off()

    cbar = fig.colorbar(hb, ax=[ax1, ax2], orientation="horizontal", fraction=0.036, pad=0.035, aspect=42)
    cbar.set_ticks([150_000, 220_000, 320_000, 450_000, 600_000, 750_000])
    cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_euro))
    cbar.ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    cbar.ax.tick_params(which="minor", length=0)
    cbar.ax.tick_params(colors="#e2e8f0", labelsize=9.5)
    cbar.set_label("Residential Sale Price (€, full-market sales, 2024–2025)", color="#cbd5e1", fontsize=10, labelpad=6)
    cbar.outline.set_edgecolor("#334155")

    fig.suptitle("Ireland Residential Property Prices (2024–2025)", color="#ffffff", fontsize=15.5, fontweight="bold", y=0.97)
    fig.text(
        0.5, 0.012,
        f"Source: Irish Property Price Register (n = {len(df):,} geocoded full-market sales across all 26 counties) · Local ECAF + OpenStreetMap + Townlands",
        color="#94a3b8", fontsize=8.5, ha="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved All-Ireland 2024-25 price map: {out_path}")
    return out_path


def make_ireland_10yr_change_map(
    df_all: pd.DataFrame,
    counties_df: pd.DataFrame,
    out_path: Path = PLOTS_DIR / "ireland_10yr_change_2015_2025.png",
) -> Path:
    df_old = _load_ireland_period(df_all, 2014, 2015)
    df_new = _load_ireland_period(df_all, 2024, 2025)
    print(f"All-Ireland 10yr change: 2014-15 n={len(df_old):,} (median €{df_old['Price'].median():,.0f}) vs 2024-25 n={len(df_new):,} (median €{df_new['Price'].median():,.0f})")

    xmin, ymin = latlon_to_mercator(np.array([51.38]), np.array([-10.65]))
    xmax, ymax = latlon_to_mercator(np.array([55.42]), np.array([-5.88]))
    xmin, ymin, xmax, ymax = float(xmin[0]), float(ymin[0]), float(xmax[0]), float(ymax[0])

    nx, ny = 320, 400
    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)
    dx_m = (xmax - xmin) / nx
    dy_m = (ymax - ymin) / ny
    sigma_x = 14000.0 / dx_m  # ~8.5 km ground kernel for smooth rural stability
    sigma_y = 14000.0 / dy_m

    def _surf(sub):
        lp = np.log10(np.clip(sub["Price"].to_numpy(), 40_000, 1_800_000))
        cnt, _, _ = np.histogram2d(sub["my"], sub["mx"], bins=[y_edges, x_edges])
        s, _, _ = np.histogram2d(sub["my"], sub["mx"], bins=[y_edges, x_edges], weights=lp)
        sc = gaussian_filter(cnt, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
        ss = gaussian_filter(s, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sl = ss / sc
        return sc, sl

    sc_old, log_old = _surf(df_old)
    sc_new, log_new = _surf(df_new)

    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    gx_m, gy_m = np.meshgrid(xc, yc)
    lon_g = np.degrees(gx_m / 6378137.0)
    lat_g = np.degrees(2.0 * np.arctan(np.exp(gy_m / 6378137.0)) - np.pi / 2.0)
    roi_union = shapely.unary_union([shapely.from_wkb(w) for w in counties_df["wkb_simple"]])
    shapely.prepare(roi_union)
    in_roi = shapely.contains_xy(roi_union, lon_g, lat_g)

    min_d = np.minimum(sc_old, sc_new)
    mask = (~in_roi) | (min_d < 0.010)

    p_old = np.power(10.0, log_old)
    p_new = np.power(10.0, log_new)
    pct_chg = np.where(mask, np.nan, (p_new / p_old - 1.0) * 100.0)
    eur_chg = np.where(mask, np.nan, (p_new - p_old) / 1000.0)

    print(
        f"Ireland grid % change p10/p50/p90: {np.nanpercentile(pct_chg, 10):.0f}% / "
        f"{np.nanpercentile(pct_chg, 50):.0f}% / {np.nanpercentile(pct_chg, 90):.0f}%"
    )
    print(
        f"Ireland grid €k change p10/p50/p90: +€{np.nanpercentile(eur_chg, 10):.0f}k / "
        f"+€{np.nanpercentile(eur_chg, 50):.0f}k / +€{np.nanpercentile(eur_chg, 90):.0f}k"
    )

    alpha = np.where(mask, 0.0, np.clip((min_d - 0.006) / 0.035, 0.25, 0.85))
    ls = LightSource(azdeg=315, altdeg=38)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 9.2), dpi=180,
        gridspec_kw={"wspace": 0.08},
        facecolor="#0b0f17",
    )

    # Panel 1: % Change
    vmin_p, vmax_p = 50.0, 180.0
    elev1 = np.where(mask, vmin_p, np.clip(pct_chg, vmin_p, vmax_p))
    rgba1 = ls.shade(elev1, cmap=plt.get_cmap("turbo"), vert_exag=0.14, blend_mode="soft", vmin=vmin_p, vmax=vmax_p)
    rgba1[:, :, 3] = alpha

    ax1.set_facecolor("#0b0f17")
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_aspect("equal")
    ctx.add_basemap(ax1, source=ESRI_DARK_BASE, zoom=7, attribution=False)
    ax1.imshow(rgba1, origin="lower", extent=(xmin, xmax, ymin, ymax), interpolation="bilinear", zorder=5)
    cs1 = ax1.contour(xc, yc, pct_chg, levels=[80, 110, 140, 170], colors="#f8fafc", linewidths=0.75, alpha=0.55, zorder=7)
    cl1 = ax1.clabel(cs1, inline=True, fmt=lambda v: f"+{int(v)}%", fontsize=7.5, colors="#f8fafc")
    for t in cl1:
        t.set_path_effects([pe.withStroke(linewidth=1.8, foreground="#0b0f17", alpha=0.88)])
    _draw_county_borders(ax1, counties_df, alpha=0.55)
    _add_city_labels(ax1, fontsize=8.0)
    ax1.set_title("Relative Growth (% Change)", color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_axis_off()

    sm1 = plt.cm.ScalarMappable(cmap="turbo", norm=Normalize(vmin=vmin_p, vmax=vmax_p))
    sm1.set_array([])
    cb1 = fig.colorbar(sm1, ax=ax1, orientation="horizontal", fraction=0.036, pad=0.03, aspect=34)
    cb1.set_ticks([60, 90, 120, 150, 180])
    cb1.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"+{int(v)}%"))
    cb1.ax.tick_params(colors="#e2e8f0", labelsize=9)
    cb1.set_label("10-Year % Change in Local Price Surface", color="#cbd5e1", fontsize=9.5, labelpad=5)
    cb1.outline.set_edgecolor("#334155")

    # Panel 2: Absolute € Change
    vmin_e, vmax_e = 75.0, 260.0
    elev2 = np.where(mask, vmin_e, np.clip(eur_chg, vmin_e, vmax_e))
    rgba2 = ls.shade(elev2, cmap=plt.get_cmap("plasma"), vert_exag=0.08, blend_mode="soft", vmin=vmin_e, vmax=vmax_e)
    rgba2[:, :, 3] = alpha

    ax2.set_facecolor("#0b0f17")
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_aspect("equal")
    ctx.add_basemap(ax2, source=ESRI_DARK_BASE, zoom=7, attribution=False)
    ax2.imshow(rgba2, origin="lower", extent=(xmin, xmax, ymin, ymax), interpolation="bilinear", zorder=5)
    cs2 = ax2.contour(xc, yc, eur_chg, levels=[100, 150, 200, 250], colors="#f8fafc", linewidths=0.75, alpha=0.55, zorder=7)
    cl2 = ax2.clabel(cs2, inline=True, fmt=lambda v: f"+€{int(v)}k", fontsize=7.5, colors="#f8fafc")
    for t in cl2:
        t.set_path_effects([pe.withStroke(linewidth=1.8, foreground="#0b0f17", alpha=0.88)])
    _draw_county_borders(ax2, counties_df, alpha=0.55)
    _add_city_labels(ax2, fontsize=8.0)
    ax2.set_title("Absolute Price Gain (+€ Added)", color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)
    ax2.set_axis_off()

    sm2 = plt.cm.ScalarMappable(cmap="plasma", norm=Normalize(vmin=vmin_e, vmax=vmax_e))
    sm2.set_array([])
    cb2 = fig.colorbar(sm2, ax=ax2, orientation="horizontal", fraction=0.036, pad=0.03, aspect=34)
    cb2.set_ticks([80, 125, 170, 215, 260])
    cb2.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"+€{int(v)}k"))
    cb2.ax.tick_params(colors="#e2e8f0", labelsize=9)
    cb2.set_label("10-Year Absolute Gain in Local Price Surface (€k)", color="#cbd5e1", fontsize=9.5, labelpad=5)
    cb2.outline.set_edgecolor("#334155")

    fig.suptitle("Ireland Housing Prices: 10-Year Change (2014–2015 vs. 2024–2025)", color="#ffffff", fontsize=15.5, fontweight="bold", y=0.97)
    fig.text(
        0.5, 0.012,
        f"Source: Irish PPR full-market sales (2014–15 n = {len(df_old):,} vs. 2024–25 n = {len(df_new):,}) · ~8.5 km Gaussian kernel masked to RoI boundaries",
        color="#94a3b8", fontsize=8.5, ha="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved All-Ireland 10-year change map: {out_path}")
    return out_path


def main():
    df_all = pd.read_parquet(ALL_GEOCODED)
    counties_df = pd.read_parquet(COUNTIES_PARQUET)
    make_ireland_current_map(df_all, counties_df)
    make_ireland_10yr_change_map(df_all, counties_df)


if __name__ == "__main__":
    main()
