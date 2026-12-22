"""Generate a 2-panel Dublin 10-year housing price change map (2014-2015 vs 2024-2025): % change and € change."""

from __future__ import annotations

from pathlib import Path

import contextily as ctx
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, Normalize
from scipy.ndimage import gaussian_filter

from .make_dublin_maps import (
    CITY_LABELS,
    ESRI_DARK_BASE,
    FINE_PRECISIONS,
    PLOTS_DIR,
    PROJECT_ROOT,
    _add_labels,
    latlon_to_mercator,
)

OLD_PATH = PROJECT_ROOT / "geo_cache" / "dublin_2014_2015_geocoded.parquet"
NEW_PATH = PROJECT_ROOT / "geo_cache" / "dublin_2024_2025_geocoded.parquet"
OUT_PATH = PLOTS_DIR / "dublin_10yr_change_2015_2025.png"


def _load_period(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.dropna(subset=["lat", "lng"]).copy()
    df = df[df["geo_precision"].isin(FINE_PRECISIONS)]
    df = df[df["Not Full Market Price"] == "No"]
    df = df[(df["Price"] >= 30_000) & (df["Price"] <= 5_000_000)].copy()
    x, y = latlon_to_mercator(df["lat"].to_numpy(), df["lng"].to_numpy())
    df["mx"] = x
    df["my"] = y
    return df


def _smooth_surface(df: pd.DataFrame, x_edges, y_edges, sigma_x: float, sigma_y: float):
    log_p = np.log10(np.clip(df["Price"].to_numpy(), 60_000, 2_500_000))
    cnt, _, _ = np.histogram2d(df["my"], df["mx"], bins=[y_edges, x_edges])
    s, _, _ = np.histogram2d(df["my"], df["mx"], bins=[y_edges, x_edges], weights=log_p)
    sc = gaussian_filter(cnt, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    ss = gaussian_filter(s, sigma=(sigma_y, sigma_x), mode="constant", cval=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth_log_p = ss / sc
    return sc, smooth_log_p


def make_dublin_10yr_change_map(
    old_path: Path = OLD_PATH,
    new_path: Path = NEW_PATH,
    out_path: Path = OUT_PATH,
) -> Path:
    df_old = _load_period(old_path)
    df_new = _load_period(new_path)

    xmin, ymin = latlon_to_mercator(np.array([53.225]), np.array([-6.485]))
    xmax, ymax = latlon_to_mercator(np.array([53.475]), np.array([-6.040]))
    xmin, ymin, xmax, ymax = float(xmin[0]), float(ymin[0]), float(xmax[0]), float(ymax[0])

    df_old = df_old[(df_old["mx"].between(xmin, xmax)) & (df_old["my"].between(ymin, ymax))]
    df_new = df_new[(df_new["mx"].between(xmin, xmax)) & (df_new["my"].between(ymin, ymax))]
    print(f"Dublin 10yr change surface: 2014-15 n={len(df_old):,} (median €{df_old['Price'].median():,.0f}) vs 2024-25 n={len(df_new):,} (median €{df_new['Price'].median():,.0f})")

    nx, ny = 340, 300
    x_edges = np.linspace(xmin, xmax, nx + 1)
    y_edges = np.linspace(ymin, ymax, ny + 1)
    dx_m = (xmax - xmin) / nx
    dy_m = (ymax - ymin) / ny
    # ~950m ground kernel so both periods have strong sample overlap
    sigma_x = 1580.0 / dx_m
    sigma_y = 1580.0 / dy_m

    sc_old, log_old = _smooth_surface(df_old, x_edges, y_edges, sigma_x, sigma_y)
    sc_new, log_new = _smooth_surface(df_new, x_edges, y_edges, sigma_x, sigma_y)

    # Require sufficient density in BOTH periods so brand-new 2024 greenfield estates don't create artifacts
    min_density = np.minimum(sc_old, sc_new)
    mask = min_density < 0.065

    price_old = np.power(10.0, log_old)
    price_new = np.power(10.0, log_new)
    pct_change = np.where(mask, np.nan, (price_new / price_old - 1.0) * 100.0)
    euro_change = np.where(mask, np.nan, (price_new - price_old) / 1000.0)  # in €k

    print(
        f"Grid % change p10/p50/p90: {np.nanpercentile(pct_change, 10):.0f}% / "
        f"{np.nanpercentile(pct_change, 50):.0f}% / {np.nanpercentile(pct_change, 90):.0f}%"
    )
    print(
        f"Grid €k change p10/p50/p90: +€{np.nanpercentile(euro_change, 10):.0f}k / "
        f"+€{np.nanpercentile(euro_change, 50):.0f}k / +€{np.nanpercentile(euro_change, 90):.0f}k"
    )

    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    alpha = np.clip((min_density - 0.045) / 0.14, 0.0, 0.85)
    alpha[mask] = 0.0
    ls = LightSource(azdeg=315, altdeg=38)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 8.6), dpi=180,
        gridspec_kw={"wspace": 0.08},
        facecolor="#0b0f17",
    )

    labels = CITY_LABELS + [("Swords", 53.460, -6.220)]

    # --- Panel 1: Percentage Change ---
    vmin_pct, vmax_pct = 35.0, 115.0
    elev1 = np.where(mask, vmin_pct, np.clip(pct_change, vmin_pct, vmax_pct))
    rgba1 = ls.shade(elev1, cmap=plt.get_cmap("turbo"), vert_exag=0.18, blend_mode="soft", vmin=vmin_pct, vmax=vmax_pct)
    rgba1[:, :, 3] = alpha

    ax1.set_facecolor("#0b0f17")
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.set_aspect("equal")
    ctx.add_basemap(ax1, source=ESRI_DARK_BASE, zoom=12, attribution=False)
    ax1.imshow(rgba1, origin="lower", extent=(xmin, xmax, ymin, ymax), interpolation="bilinear", zorder=5)

    cs1 = ax1.contour(xc, yc, pct_change, levels=[50, 70, 90, 110], colors="#f8fafc", linewidths=0.85, alpha=0.62, zorder=7)
    cl1 = ax1.clabel(cs1, inline=True, fmt=lambda v: f"+{int(v)}%", fontsize=8, colors="#f8fafc")
    for t in cl1:
        t.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#0b0f17", alpha=0.88)])
    _add_labels(ax1, labels, fontsize=8.2)
    ax1.set_title("Relative Growth (% Change)", color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
    ax1.set_axis_off()

    sm1 = plt.cm.ScalarMappable(cmap="turbo", norm=Normalize(vmin=vmin_pct, vmax=vmax_pct))
    sm1.set_array([])
    cb1 = fig.colorbar(sm1, ax=ax1, orientation="horizontal", fraction=0.04, pad=0.03, aspect=34)
    cb1.set_ticks([40, 60, 80, 100])
    cb1.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"+{int(v)}%"))
    cb1.ax.tick_params(colors="#e2e8f0", labelsize=9)
    cb1.set_label("10-Year % Change in Local Price Surface", color="#cbd5e1", fontsize=9.5, labelpad=5)
    cb1.outline.set_edgecolor("#334155")

    # --- Panel 2: Absolute Euro Change ---
    vmin_eur, vmax_eur = 120.0, 420.0
    elev2 = np.where(mask, vmin_eur, np.clip(euro_change, vmin_eur, vmax_eur))
    rgba2 = ls.shade(elev2, cmap=plt.get_cmap("plasma"), vert_exag=0.06, blend_mode="soft", vmin=vmin_eur, vmax=vmax_eur)
    rgba2[:, :, 3] = alpha

    ax2.set_facecolor("#0b0f17")
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_aspect("equal")
    ctx.add_basemap(ax2, source=ESRI_DARK_BASE, zoom=12, attribution=False)
    ax2.imshow(rgba2, origin="lower", extent=(xmin, xmax, ymin, ymax), interpolation="bilinear", zorder=5)

    cs2 = ax2.contour(xc, yc, euro_change, levels=[150, 225, 300, 375], colors="#f8fafc", linewidths=0.85, alpha=0.62, zorder=7)
    cl2 = ax2.clabel(cs2, inline=True, fmt=lambda v: f"+€{int(v)}k", fontsize=8, colors="#f8fafc")
    for t in cl2:
        t.set_path_effects([pe.withStroke(linewidth=2.0, foreground="#0b0f17", alpha=0.88)])
    _add_labels(ax2, labels, fontsize=8.2)
    ax2.set_title("Absolute Price Gain (+€ Added)", color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
    ax2.set_axis_off()

    sm2 = plt.cm.ScalarMappable(cmap="plasma", norm=Normalize(vmin=vmin_eur, vmax=vmax_eur))
    sm2.set_array([])
    cb2 = fig.colorbar(sm2, ax=ax2, orientation="horizontal", fraction=0.04, pad=0.03, aspect=34)
    cb2.set_ticks([150, 225, 300, 375])
    cb2.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"+€{int(v)}k"))
    cb2.ax.tick_params(colors="#e2e8f0", labelsize=9)
    cb2.set_label("10-Year Absolute Gain in Local Price Surface (€k)", color="#cbd5e1", fontsize=9.5, labelpad=5)
    cb2.outline.set_edgecolor("#334155")

    fig.suptitle(
        "Dublin Housing Prices: 10-Year Change (2014–2015 vs. 2024–2025)",
        color="#ffffff", fontsize=15.5, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.012,
        f"Source: Irish PPR full-market residential sales (2014–15 n = {len(df_old):,} vs. 2024–25 n = {len(df_new):,}) · ~950m Gaussian kernel, masked to areas active in both periods",
        color="#94a3b8", fontsize=8.5, ha="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved Dublin 10-year change map: {out_path}")
    return out_path


if __name__ == "__main__":
    make_dublin_10yr_change_map()
