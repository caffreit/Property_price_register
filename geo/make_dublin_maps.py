"""Generate static Dublin housing price maps (hex-binned + shaded relief surface)."""

from __future__ import annotations

import math
from pathlib import Path

import contextily as ctx
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, LogNorm
from scipy.ndimage import gaussian_filter

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "geo_cache" / "dublin_2024_2025_geocoded.parquet"
PLOTS_DIR = PROJECT_ROOT / "plots"

FINE_PRECISIONS = {
    "rooftop_eircode",
    "rooftop_address",
    "street_interpolated",
    "rooftop_building",
    "street_exact",
    "estate_or_place",
    "street_fuzzy",
}

# Landmarks for crisp geographic orientation
COUNTY_LABELS = [
    ("Balbriggan", 53.610, -6.183),
    ("Skerries", 53.581, -6.108),
    ("Swords", 53.460, -6.220),
    ("Malahide", 53.451, -6.154),
    ("Howth", 53.386, -6.067),
    ("Blanchardstown", 53.388, -6.378),
    ("City Centre", 53.349, -6.260),
    ("Lucan", 53.356, -6.449),
    ("Tallaght", 53.287, -6.373),
    ("Ballsbridge", 53.329, -6.229),
    ("Blackrock", 53.301, -6.178),
    ("Dalkey", 53.277, -6.105),
]

ESRI_DARK_BASE = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"

CITY_LABELS = [
    ("Malahide", 53.451, -6.154),
    ("Howth", 53.388, -6.063),
    ("Clontarf", 53.364, -6.200),
    ("Finglas", 53.392, -6.298),
    ("Castleknock", 53.374, -6.366),
    ("City Centre", 53.349, -6.260),
    ("Ballyfermot", 53.343, -6.356),
    ("Ranelagh", 53.322, -6.264),
    ("Ballsbridge", 53.332, -6.218),
    ("Crumlin", 53.318, -6.322),
    ("Dundrum", 53.289, -6.246),
    ("Blackrock", 53.301, -6.176),
    ("Dalkey", 53.277, -6.103),
    ("Tallaght", 53.287, -6.373),
    ("Lucan", 53.356, -6.449),
]


def latlon_to_mercator(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert WGS84 lat/lon arrays to Web Mercator (EPSG:3857) meters."""
    r = 6378137.0
    x = np.radians(lon) * r
    y = np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0)) * r
    return x, y


def _fmt_euro(val: float, _pos=None) -> str:
    if val >= 1_000_000:
        return f"€{val / 1_000_000:.1f}M"
    return f"€{int(round(val / 1_000))}k"


def _regular_hex_gridsize(nx: int, xmin: float, xmax: float, ymin: float, ymax: float) -> tuple[int, int]:
    """Compute matplotlib hexbin (nx, ny) so hexagons are geometrically regular (1:1 aspect) in data coords."""
    ny = max(1, int(round(nx * (ymax - ymin) / (xmax - xmin) / math.sqrt(3.0))))
    return (nx, ny)


def _add_labels(ax, labels: list[tuple[str, float, float]], fontsize: float = 8.2):
    """Clean editorial labels: muted warm off-white, regular weight, crisp dot + soft subtle shadow (no meme stroke)."""
    shadow = [pe.SimplePatchShadow(offset=(0.8, -0.8), shadow_rgbFace="#05080f", alpha=0.65), pe.Normal()]
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    y_off = (ymax - ymin) * 0.012
    for name, lat, lon in labels:
        x, y = latlon_to_mercator(np.array([lat]), np.array([lon]))
        x, y = float(x[0]), float(y[0])
        if xmin <= x <= xmax and ymin <= y <= ymax:
            ax.scatter([x], [y], s=10, color="#e2e8f0", edgecolor="#0b0f17", linewidth=0.5, alpha=0.85, zorder=9)
            ax.text(
                x, y + y_off, name,
                color="#e8edf3",
                fontsize=fontsize,
                fontweight="medium",
                ha="center",
                va="bottom",
                path_effects=shadow,
                zorder=10,
            )


def load_clean_dublin(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load geocoded Dublin sales filtered to street/rooftop precision and full-market residential prices."""
    df = pd.read_parquet(path)
    df = df.dropna(subset=["lat", "lng"]).copy()
    df = df[df["geo_precision"].isin(FINE_PRECISIONS)]
    df = df[df["Not Full Market Price"] == "No"]
    # Filter extreme commercial/institutional multi-unit block sales (> €5M) or tiny nominal sums (< €50k)
    df = df[(df["Price"] >= 50_000) & (df["Price"] <= 5_000_000)].copy()
    x, y = latlon_to_mercator(df["lat"].to_numpy(), df["lng"].to_numpy())
    df["mx"] = x
    df["my"] = y
    return df


def make_hex_map(df: pd.DataFrame, out_path: Path = PLOTS_DIR / "dublin_2024_2025_hex_prices.png") -> Path:
    """Create a 2-panel hex-binned median price map (County Dublin + Greater Dublin City zoom)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16, 8.2), dpi=180,
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.04},
        facecolor="#0b0f17",
    )

    norm = LogNorm(vmin=250_000, vmax=1_250_000)
    cmap = "inferno"

    # Panel 1: Full County Dublin
    c_xmin, c_ymin = latlon_to_mercator(np.array([53.195]), np.array([-6.54]))
    c_xmax, c_ymax = latlon_to_mercator(np.array([53.635]), np.array([-6.02]))

    ax1.set_facecolor("#0b0f17")
    ax1.set_xlim(float(c_xmin[0]), float(c_xmax[0]))
    ax1.set_ylim(float(c_ymin[0]), float(c_ymax[0]))
    ax1.set_aspect("equal")
    ctx.add_basemap(ax1, source=ESRI_DARK_BASE, zoom=11, attribution=False)

    hb1 = ax1.hexbin(
        df["mx"], df["my"], C=df["Price"],
        reduce_C_function=np.median,
        gridsize=_regular_hex_gridsize(36, float(c_xmin[0]), float(c_xmax[0]), float(c_ymin[0]), float(c_ymax[0])),
        extent=(float(c_xmin[0]), float(c_xmax[0]), float(c_ymin[0]), float(c_ymax[0])),
        mincnt=3,
        cmap=cmap,
        norm=norm,
        alpha=0.86,
        edgecolors="#0b0f17",
        linewidths=0.35,
        zorder=5,
    )
    _add_labels(ax1, COUNTY_LABELS, fontsize=8)
    ax1.set_title("County Dublin — Median Sale Price (2024–2025)", color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)
    ax1.set_axis_off()

    # Panel 2: Zoomed Dublin City & Suburbs
    z_xmin, z_ymin = latlon_to_mercator(np.array([53.242]), np.array([-6.465]))
    z_xmax, z_ymax = latlon_to_mercator(np.array([53.438]), np.array([-6.050]))

    ax2.set_facecolor("#0b0f17")
    ax2.set_xlim(float(z_xmin[0]), float(z_xmax[0]))
    ax2.set_ylim(float(z_ymin[0]), float(z_ymax[0]))
    ax2.set_aspect("equal")
    ctx.add_basemap(ax2, source=ESRI_DARK_BASE, zoom=12, attribution=False)

    sub = df[
        (df["mx"] >= float(z_xmin[0])) & (df["mx"] <= float(z_xmax[0]))
        & (df["my"] >= float(z_ymin[0])) & (df["my"] <= float(z_ymax[0]))
    ]
    hb2 = ax2.hexbin(
        sub["mx"], sub["my"], C=sub["Price"],
        reduce_C_function=np.median,
        gridsize=_regular_hex_gridsize(48, float(z_xmin[0]), float(z_xmax[0]), float(z_ymin[0]), float(z_ymax[0])),
        extent=(float(z_xmin[0]), float(z_xmax[0]), float(z_ymin[0]), float(z_ymax[0])),
        mincnt=3,
        cmap=cmap,
        norm=norm,
        alpha=0.86,
        edgecolors="#0b0f17",
        linewidths=0.3,
        zorder=5,
    )
    _add_labels(ax2, CITY_LABELS, fontsize=8.5)
    ax2.set_title("Greater Dublin & M50 Ring — Street-Level Zoom", color="#f8fafc", fontsize=12.5, fontweight="bold", pad=10)
    ax2.set_axis_off()

    # Draw zoom box on Panel 1
    rect_x = [float(z_xmin[0]), float(z_xmax[0]), float(z_xmax[0]), float(z_xmin[0]), float(z_xmin[0])]
    rect_y = [float(z_ymin[0]), float(z_ymin[0]), float(z_ymax[0]), float(z_ymax[0]), float(z_ymin[0])]
    ax1.plot(rect_x, rect_y, color="#38bdf8", linewidth=1.2, linestyle="--", alpha=0.85, zorder=9)

    # Shared colorbar
    cbar = fig.colorbar(hb2, ax=[ax1, ax2], orientation="horizontal", fraction=0.04, pad=0.04, aspect=42)
    cbar.set_ticks([250_000, 350_000, 500_000, 700_000, 950_000, 1_250_000])
    cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_euro))
    cbar.ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    cbar.ax.tick_params(which="minor", length=0)
    cbar.ax.tick_params(colors="#e2e8f0", labelsize=9.5)
    cbar.set_label("Median Full-Market Residential Sale Price (min. 3 sales/hex)", color="#cbd5e1", fontsize=10, labelpad=6)
    cbar.outline.set_edgecolor("#334155")

    fig.suptitle(
        "Dublin Residential Property Prices (2024–2025)",
        color="#ffffff", fontsize=15.5, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.012,
        f"Source: Irish Property Price Register (n = {len(df):,} street/rooftop-geocoded full-market sales, €50k–€5M) · Geocoded via ECAF + OpenStreetMap · Basemap: Esri",
        color="#94a3b8", fontsize=8.5, ha="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved hex price map: {out_path}")
    return out_path


def make_relief_map(df: pd.DataFrame, out_path: Path = PLOTS_DIR / "dublin_2024_2025_price_relief.png") -> Path:
    """Create a 3D hillshaded 'topographic relief' surface of Dublin housing prices with euro contours."""
    xmin, ymin = latlon_to_mercator(np.array([53.225]), np.array([-6.485]))
    xmax, ymax = latlon_to_mercator(np.array([53.475]), np.array([-6.040]))
    xmin, ymin, xmax, ymax = float(xmin[0]), float(ymin[0]), float(xmax[0]), float(ymax[0])

    sub = df[
        (df["mx"] >= xmin) & (df["mx"] <= xmax)
        & (df["my"] >= ymin) & (df["my"] <= ymax)
    ].copy()

    # Clamp single-sale outliers for smooth surface stability (geometric-mean / log-price surface)
    log_p = np.log10(np.clip(sub["Price"].to_numpy(), 120_000, 2_500_000))

    nx, ny = 360, 320
    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)

    # Bin counts & log-price sums
    count_grid, _, _ = np.histogram2d(sub["my"], sub["mx"], bins=[y_edges, x_edges])
    sum_grid, _, _ = np.histogram2d(sub["my"], sub["mx"], bins=[y_edges, x_edges], weights=log_p)

    # Gaussian kernel smoothing (~750m sigma in Web Mercator meters; note cos(53.35°)≈0.597 scaling)
    dx_m = (xmax - xmin) / nx
    dy_m = (ymax - ymin) / ny
    sigma_x = 1250.0 / dx_m  # ~750m ground distance
    sigma_y = 1250.0 / dy_m

    smooth_count = gaussian_filter(count_grid, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    smooth_sum = gaussian_filter(sum_grid, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)

    # Density mask: hide open water (Dublin Bay), mountains, and empty rural areas
    density_mask = smooth_count < 0.055
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth_log_p = np.where(density_mask, np.nan, smooth_sum / smooth_count)

    smooth_price = np.power(10.0, smooth_log_p)

    # Build 3D hillshaded RGBA layer using LightSource
    vmin_log, vmax_log = np.log10(280_000), np.log10(1_150_000)
    elev = np.where(density_mask, vmin_log, np.clip(smooth_log_p, vmin_log, vmax_log))
    ls = LightSource(azdeg=315, altdeg=38)
    rgba = ls.shade(
        elev,
        cmap=plt.get_cmap("magma"),
        vert_exag=35.0,
        blend_mode="soft",
        vmin=vmin_log,
        vmax=vmax_log,
    )
    # Set alpha smoothly from density so coastline/edges feather cleanly
    alpha = np.clip((smooth_count - 0.04) / 0.14, 0.0, 0.86)
    alpha[density_mask] = 0.0
    rgba[:, :, 3] = alpha

    fig, ax = plt.subplots(figsize=(12.5, 10.0), dpi=180, facecolor="#0b0f17")
    ax.set_facecolor("#0b0f17")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    ctx.add_basemap(ax, source=ESRI_DARK_BASE, zoom=12, attribution=False)

    ax.imshow(
        rgba,
        origin="lower",
        extent=(xmin, xmax, ymin, ymax),
        interpolation="bilinear",
        zorder=5,
    )

    # Iso-price contour lines
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    levels = [350_000, 450_000, 600_000, 800_000, 1_000_000]
    cs = ax.contour(
        xc, yc, smooth_price,
        levels=levels,
        colors="#f8fafc",
        linewidths=0.85,
        alpha=0.58,
        zorder=7,
    )
    clabels = ax.clabel(
        cs,
        inline=True,
        fmt=lambda v: _fmt_euro(v),
        fontsize=8,
        colors="#f8fafc",
    )
    for txt in clabels:
        txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#0b0f17", alpha=0.85)])

    _add_labels(ax, CITY_LABELS + [("Swords", 53.460, -6.220)], fontsize=9)
    ax.set_axis_off()

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap="magma", norm=LogNorm(vmin=280_000, vmax=1_150_000))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.036, pad=0.03, aspect=40)
    cbar.set_ticks([280_000, 350_000, 450_000, 600_000, 800_000, 1_000_000, 1_150_000])
    cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_euro))
    cbar.ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    cbar.ax.tick_params(which="minor", length=0)
    cbar.ax.tick_params(colors="#e2e8f0", labelsize=9.5)
    cbar.set_label("Smoothed Local Residential Price Surface (~750m kernel, shaded relief + iso-price contours)", color="#cbd5e1", fontsize=10, labelpad=6)
    cbar.outline.set_edgecolor("#334155")

    ax.set_title(
        "Dublin Housing Price Topography — Shaded Relief Map (2024–2025)",
        color="#ffffff", fontsize=14.5, fontweight="bold", pad=12,
    )
    fig.text(
        0.5, 0.014,
        f"Source: Irish PPR (n = {len(sub):,} street/rooftop full-market sales in Greater Dublin) · Peak prices rise like terrain (Blackrock, Dalkey, Ranelagh, Ballsbridge, Howth, Malahide)",
        color="#94a3b8", fontsize=8.5, ha="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved shaded relief map: {out_path}")
    return out_path


def main():
    df = load_clean_dublin()
    print(f"Loaded {len(df):,} clean street/rooftop full-market Dublin sales for static mapping")
    make_hex_map(df)
    make_relief_map(df)


if __name__ == "__main__":
    main()
