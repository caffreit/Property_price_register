"""Visualization functions for Property Price Register analysis."""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.cm import YlOrRd
from matplotlib.axes import Axes

from .utils import (
    gini_coefficient,
    lorenz_curve,
    calculate_time_aggregations,
    calculate_period_percentiles,
    smooth_series,
)


def setup_plot_style():
    """Configure matplotlib style settings."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["font.size"] = 12


def plot_time_series(
    df: pd.DataFrame, freq: str = "M", figsize: tuple = (24, 6)
) -> plt.Figure:
    """
    Plot number of sales and total value over time.

    Args:
        df: DataFrame with property data
        freq: Time frequency ('M', 'Q', 'Y')
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    counts, sales = calculate_time_aggregations(df, freq)
    period = df["date_of_sale"].dt.to_period(freq)
    mean_prices = df.groupby(period)["Price"].mean()
    median_prices = df.groupby(period)["Price"].median()
    mean_prices.index = mean_prices.index.astype(str).map(pd.to_datetime)
    median_prices.index = median_prices.index.astype(str).map(pd.to_datetime)

    freq_names = {"M": "Month", "Q": "Quarter", "Y": "Year"}
    freq_name = freq_names.get(freq, freq)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)

    # Plot counts
    ax1.plot(
        counts.index,
        counts.values,
        color="#1f77b4",
        linewidth=2,
        marker="o" if freq != "M" else "",
    )
    ax1.set_title(f"Number of Property Sales per {freq_name}")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Number of Sales")
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis="x", rotation=45)

    # Plot sales value
    ax2.plot(
        sales.index,
        sales.values / 1_000_000,
        color="#2ca02c",
        linewidth=2,
        marker="o" if freq != "M" else "",
    )
    ax2.set_title(f"Total Value of Property Sales per {freq_name}")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Total Sales (Millions €)")
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis="x", rotation=45)

    # Plot mean/median prices
    ax3.plot(
        mean_prices.index,
        mean_prices.values / 1_000,
        color="#d62728",
        linewidth=2,
        label="Mean",
    )
    ax3.plot(
        median_prices.index,
        median_prices.values / 1_000,
        color="#9467bd",
        linewidth=2,
        linestyle="--",
        label="Median",
    )
    ax3.set_title(f"Mean and Median Property Price per {freq_name}")
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Price (Thousands €)")
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis="x", rotation=45)
    ax3.legend()

    # Add value labels for yearly data
    if freq == "Y":
        for x, y in zip(counts.index, counts.values):
            ax1.annotate(
                f"{y:,.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
            )
        for x, y in zip(sales.index, sales.values / 1_000_000):
            ax2.annotate(
                f"{y:,.0f}M",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
            )
        for x, y in zip(mean_prices.index, mean_prices.values / 1_000):
            ax3.annotate(
                f"{y:,.0f}k",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
            )

    plt.tight_layout()
    return fig


def _time_series_freq_name(freq: str) -> str:
    freq_names = {"M": "Month", "Q": "Quarter", "Y": "Year"}
    return freq_names.get(freq, freq)


def _time_series_marker(freq: str) -> str:
    return "o" if freq != "M" else ""


def _standard_font_sizes(font_sizes: dict | None = None) -> dict:
    fs = {"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14}
    if font_sizes:
        fs.update(font_sizes)
    return fs


# A consistent, more-square default used across single-panel plots.
_STANDARD_FIGSIZE_SQUARE: tuple = (11, 8)


def plot_time_series_counts(
    df: pd.DataFrame,
    freq: str = "M",
    figsize: tuple = _STANDARD_FIGSIZE_SQUARE,
    font_sizes: dict | None = None,
) -> plt.Figure:
    """Plot number of sales over time (single plot)."""
    fs = _standard_font_sizes(font_sizes)
    counts, _sales = calculate_time_aggregations(df, freq)
    freq_name = _time_series_freq_name(freq)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        counts.index,
        counts.values,
        color="#1f77b4",
        linewidth=2,
        marker=_time_series_marker(freq),
    )
    ax.set_title(f"Number of Property Sales per {freq_name}", fontsize=fs["title"])
    ax.set_xlabel("Date", fontsize=fs["label"])
    ax.set_ylabel("Number of Sales", fontsize=fs["label"])
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])

    if freq == "Y":
        for x, y in zip(counts.index, counts.values):
            ax.annotate(
                f"{y:,.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=fs["tick"],
            )

    plt.tight_layout()
    return fig


def plot_time_series_sales_value(
    df: pd.DataFrame,
    freq: str = "M",
    figsize: tuple = _STANDARD_FIGSIZE_SQUARE,
    font_sizes: dict | None = None,
) -> plt.Figure:
    """Plot total sales value over time (single plot)."""
    fs = _standard_font_sizes(font_sizes)
    _counts, sales = calculate_time_aggregations(df, freq)
    freq_name = _time_series_freq_name(freq)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        sales.index,
        sales.values / 1_000_000,
        color="#2ca02c",
        linewidth=2,
        marker=_time_series_marker(freq),
    )
    ax.set_title(f"Total Value of Property Sales per {freq_name}", fontsize=fs["title"])
    ax.set_xlabel("Date", fontsize=fs["label"])
    ax.set_ylabel("Total Sales (Millions €)", fontsize=fs["label"])
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])

    if freq == "Y":
        for x, y in zip(sales.index, sales.values / 1_000_000):
            ax.annotate(
                f"{y:,.0f}M",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=fs["tick"],
            )

    plt.tight_layout()
    return fig


def plot_time_series_mean_median_price(
    df: pd.DataFrame,
    freq: str = "M",
    figsize: tuple = _STANDARD_FIGSIZE_SQUARE,
    font_sizes: dict | None = None,
) -> plt.Figure:
    """Plot mean and median prices over time (single plot)."""
    fs = _standard_font_sizes(font_sizes)
    period = df["date_of_sale"].dt.to_period(freq)
    mean_prices = df.groupby(period)["Price"].mean()
    median_prices = df.groupby(period)["Price"].median()
    mean_prices.index = mean_prices.index.astype(str).map(pd.to_datetime)
    median_prices.index = median_prices.index.astype(str).map(pd.to_datetime)

    freq_name = _time_series_freq_name(freq)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        mean_prices.index,
        mean_prices.values / 1_000,
        color="#d62728",
        linewidth=2,
        label="Mean",
        marker=_time_series_marker(freq),
    )
    ax.plot(
        median_prices.index,
        median_prices.values / 1_000,
        color="#9467bd",
        linewidth=2,
        linestyle="--",
        label="Median",
        marker=_time_series_marker(freq),
    )
    ax.set_title(
        f"Mean and Median Property Price per {freq_name}", fontsize=fs["title"]
    )
    ax.set_xlabel("Date", fontsize=fs["label"])
    ax.set_ylabel("Price (Thousands €)", fontsize=fs["label"])
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])
    ax.legend(
        loc="upper left",
        fontsize=fs["legend"],
        title_fontsize=fs["legend_title"],
        frameon=True,
    )

    if freq == "Y":
        for x, y in zip(mean_prices.index, mean_prices.values / 1_000):
            ax.annotate(
                f"{y:,.0f}k",
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=fs["tick"],
            )

    plt.tight_layout()
    return fig


def plot_monthly_seasonality(df: pd.DataFrame, figsize: tuple = (18, 10)) -> plt.Figure:
    """
    Extract and plot month-of-year seasonality for sales counts, total value, and mean price.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    df = df.copy()
    df["year"] = df["date_of_sale"].dt.year
    df["month"] = df["date_of_sale"].dt.month

    monthly_counts = df.groupby(["year", "month"]).size().groupby("month").mean()
    monthly_sales = df.groupby(["year", "month"])["Price"].sum().groupby("month").mean()
    monthly_mean_price = (
        df.groupby(["year", "month"])["Price"].mean().groupby("month").mean()
    )

    months = range(1, 13)
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].plot(
        months, monthly_counts.values, marker="o", linewidth=2, color="#1f77b4"
    )
    axes[0].set_title("Seasonality: Average Monthly Sales Count")
    axes[0].set_ylabel("Average Sales")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        months,
        monthly_sales.values / 1_000_000,
        marker="o",
        linewidth=2,
        color="#2ca02c",
    )
    axes[1].set_title("Seasonality: Average Monthly Sales Value")
    axes[1].set_ylabel("Average Value (Millions €)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        months,
        monthly_mean_price.values / 1_000,
        marker="o",
        linewidth=2,
        color="#d62728",
    )
    axes[2].set_title("Seasonality: Average Monthly Mean Price")
    axes[2].set_ylabel("Average Mean Price (Thousands €)")
    axes[2].set_xlabel("Month")
    axes[2].set_xticks(months)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_price_distribution_over_time(
    df: pd.DataFrame,
    freq: str = "M",
    figsize: tuple = (10, 8),
    font_sizes: dict | None = None,
) -> plt.Figure:
    """
    Plot price distribution over time with mean and percentile bands.

    Args:
        df: DataFrame with property data
        freq: Time frequency ('M', 'Q', 'Y')
        figsize: Figure size tuple
        font_sizes: Optional dict to control font sizes (title/label/tick/legend/legend_title)

    Returns:
        matplotlib Figure
    """
    fs = {
        "title": 15,
        "label": 12,
        "tick": 11,
        "legend": 11,
        "legend_title": 11,
    }
    if font_sizes:
        fs.update(font_sizes)

    period_stats = df.groupby(df["date_of_sale"].dt.to_period(freq))["Price"].agg(
        [
            "mean",
            "std",
            "median",
            lambda x: x.quantile(0.25),
            lambda x: x.quantile(0.75),
            lambda x: x.quantile(0.05),
            lambda x: x.quantile(0.95),
        ]
    )
    period_stats.columns = ["mean", "std", "median", "q25", "q75", "q05", "q95"]
    period_stats.index = period_stats.index.astype(str).map(pd.to_datetime)

    fig, ax = plt.subplots(figsize=figsize)

    # Plot mean line
    ax.plot(
        period_stats.index,
        period_stats["mean"] / 1_000,
        "b-",
        label="Mean",
        linewidth=2,
    )

    # Plot IQR
    ax.fill_between(
        period_stats.index,
        period_stats["q25"] / 1_000,
        period_stats["q75"] / 1_000,
        alpha=0.3,
        color="blue",
        label="IQR (25-75th percentile)",
    )

    # Plot 5th-95th percentile range
    ax.fill_between(
        period_stats.index,
        period_stats["q05"] / 1_000,
        period_stats["q95"] / 1_000,
        alpha=0.2,
        color="gray",
        label="5-95th percentile",
    )

    freq_title = {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}.get(freq, str(freq))
    ax.set_title(f"{freq_title} Price Distribution", fontsize=fs["title"])
    ax.set_xlabel("Date", fontsize=fs["label"])
    ax.set_ylabel("Price (Thousands €)", fontsize=fs["label"])
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])
    ax.grid(True)
    ax.legend(
        loc="upper left",
        fontsize=fs["legend"],
        title_fontsize=fs["legend_title"],
    )

    plt.tight_layout()
    return fig


def plot_secondhand_sales_by_relative_price_tier(
    df: pd.DataFrame,
    freq: str = "Q",
    ratio_bins: list[float] | None = None,
    ratio_labels: list[str] | None = None,
    full_market_only: bool = True,
    font_sizes: dict | None = None,
    figsize: tuple = _STANDARD_FIGSIZE_SQUARE,
) -> plt.Figure:
    """
    Plot second-hand sales counts over time by "relative price tier".

    The tier is defined as Price / median_price(period), where the median is computed
    nationally (not by county). This avoids the "fixed buckets drift" problem when
    nominal prices rise over time.

    Args:
        df: DataFrame with property data
        freq: Period frequency ('M', 'Q', 'Y')
        ratio_bins: Optional list of bin edges for Price/Median ratio
        ratio_labels: Optional list of labels for ratio bins
        full_market_only: If True and the column exists, exclude "Not Full Market Price" sales
        font_sizes: Optional dict to control font sizes (title/label/tick/legend/legend_title)
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    fs = {"title": 16, "label": 14, "tick": 12, "legend": 12, "legend_title": 12}
    if font_sizes:
        fs.update(font_sizes)

    # Default tiering: split tails for more detail
    if ratio_bins is None:
        ratio_bins = [0.0, 0.5, 0.7, 0.9, 1.1, 1.4, 1.6, float("inf")]
    if ratio_labels is None:
        ratio_labels = [
            "<0.5× median",
            "0.5–0.7×",
            "0.7–0.9×",
            "0.9–1.1×",
            "1.1–1.4×",
            "1.4–1.6×",
            ">1.6×",
        ]

    if len(ratio_bins) != len(ratio_labels) + 1:
        raise ValueError(
            "ratio_bins must have exactly one more element than ratio_labels"
        )

    # Work on a minimal copy to keep this fast on large datasets
    required_cols = ["date_of_sale", "Price", "Description of Property"]
    if full_market_only and "Not Full Market Price" in df.columns:
        required_cols.append("Not Full Market Price")
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for plot: {missing}")

    data = df[required_cols].copy()

    # Filter to second-hand sales (using the PPR label used elsewhere in the project)
    data = data[
        data["Description of Property"] == "Second-Hand Dwelling house /Apartment"
    ]

    # Optionally exclude non-full-market transactions (if present)
    if full_market_only and "Not Full Market Price" in data.columns:
        nfmp = data["Not Full Market Price"].astype(str).str.strip().str.lower()
        data = data[nfmp == "no"]

    # Compute period median and the relative price ratio
    period = data["date_of_sale"].dt.to_period(freq)
    period_median = data.groupby(period, observed=True)["Price"].median()

    data["period"] = period
    data["period_median"] = data["period"].map(period_median)
    data = data[
        data["period_median"].notna()
        & (data["period_median"] > 0)
        & data["Price"].notna()
    ]
    data["price_to_median"] = data["Price"] / data["period_median"]

    # Bucket sales into relative price tiers
    data["tier"] = pd.cut(
        data["price_to_median"],
        bins=ratio_bins,
        labels=ratio_labels,
        include_lowest=True,
        right=False,
    )

    tier_counts = (
        data.groupby(["period", "tier"], observed=True)
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    # Convert PeriodIndex to timestamps for plotting (period start)
    if isinstance(tier_counts.index, pd.PeriodIndex):
        tier_counts.index = tier_counts.index.to_timestamp()
    else:
        tier_counts.index = pd.to_datetime(tier_counts.index)

    # Ensure tiers are in the intended order
    tier_counts = tier_counts.reindex(columns=ratio_labels, fill_value=0)

    freq_title = {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}.get(freq, str(freq))

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.YlOrRd(np.linspace(0.25, 0.95, len(ratio_labels)))

    # Plot each tier: smoothed line + raw dots
    n_points = len(tier_counts.index)
    smooth_window = 7  # good default for yearly series
    smooth_poly = 2

    smoothed_last_vals: dict[str, float] = {}
    for i, label in enumerate(ratio_labels):
        y_raw = tier_counts[label].astype(float)
        y_smooth = (
            smooth_series(y_raw, window=smooth_window, poly_order=smooth_poly)
            if n_points >= 5
            else y_raw.values
        )

        ax.plot(
            tier_counts.index,
            y_smooth,
            linewidth=2.5,
            color=colors[i],
        )
        smoothed_last_vals[label] = (
            float(y_smooth[-1]) if len(y_smooth) else float("nan")
        )

    # Directly label each line at the right edge (so the legend isn't required)
    last_x = tier_counts.index.max()
    if pd.notna(last_x):
        # Extend x-axis so labels sit in empty space (avoid overlap with lines)
        if freq == "Y":
            x_right = pd.Timestamp("2027-12-31")
        else:
            pad_days = 180 if freq in {"Q", "Y"} else 45
            x_right = last_x + pd.Timedelta(days=pad_days)

        ax.set_xlim(tier_counts.index.min(), x_right)

        # Label using smoothed end values so text aligns to the trend
        last_vals = smoothed_last_vals or {
            lbl: float(tier_counts[lbl].iloc[-1]) for lbl in ratio_labels
        }
        # Order labels by y position and add small vertical offsets to reduce overlap
        ordered = sorted(last_vals.items(), key=lambda kv: kv[1])
        offsets = np.linspace(-28, 28, len(ordered)) if len(ordered) > 1 else [0]
        offset_map = {lbl: offsets[i] for i, (lbl, _v) in enumerate(ordered)}

        for i, label in enumerate(ratio_labels):
            y = last_vals[label]
            ax.annotate(
                label,
                xy=(x_right, y),
                xytext=(-8, offset_map.get(label, 0)),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=fs["legend"],
                color=colors[i],
                clip_on=False,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
            )

    ax.set_title(
        f"Second-Hand Sales Count by Relative Price Tier\n"
        f"(Price / {freq_title.lower()} national median; {freq_title} aggregation)",
        fontsize=fs["title"],
    )
    ax.set_xlabel("Date", fontsize=fs["label"])
    ax.set_ylabel("Number of Sales", fontsize=fs["label"])
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])

    return fig


def plot_secondhand_sales_fraction_by_relative_price_tier(
    df: pd.DataFrame,
    freq: str = "Y",
    ratio_bins: list[float] | None = None,
    ratio_labels: list[str] | None = None,
    full_market_only: bool = True,
    font_sizes: dict | None = None,
    figsize: tuple = _STANDARD_FIGSIZE_SQUARE,
) -> plt.Figure:
    """
    Plot fraction of second-hand sales over time by "relative price tier".

    Uses the same tier definition as `plot_secondhand_sales_by_relative_price_tier`,
    but normalizes each period to 100% so you can see composition shifts.
    """
    fs = {"title": 16, "label": 14, "tick": 12, "legend": 12, "legend_title": 12}
    if font_sizes:
        fs.update(font_sizes)

    # Reuse the defaults from the count plot
    if ratio_bins is None:
        ratio_bins = [0.0, 0.5, 0.7, 0.9, 1.1, 1.4, 1.6, float("inf")]
    if ratio_labels is None:
        ratio_labels = [
            "<0.5× median",
            "0.5–0.7×",
            "0.7–0.9×",
            "0.9–1.1×",
            "1.1–1.4×",
            "1.4–1.6×",
            ">1.6×",
        ]
    if len(ratio_bins) != len(ratio_labels) + 1:
        raise ValueError(
            "ratio_bins must have exactly one more element than ratio_labels"
        )

    # Compute counts using the existing function's logic by calling it indirectly:
    # we replicate the minimal-data computation here to keep it standalone.
    required_cols = ["date_of_sale", "Price", "Description of Property"]
    if full_market_only and "Not Full Market Price" in df.columns:
        required_cols.append("Not Full Market Price")
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for plot: {missing}")

    data = df[required_cols].copy()
    data = data[
        data["Description of Property"] == "Second-Hand Dwelling house /Apartment"
    ]
    if full_market_only and "Not Full Market Price" in data.columns:
        nfmp = data["Not Full Market Price"].astype(str).str.strip().str.lower()
        data = data[nfmp == "no"]

    period = data["date_of_sale"].dt.to_period(freq)
    period_median = data.groupby(period, observed=True)["Price"].median()
    data["period"] = period
    data["period_median"] = data["period"].map(period_median)
    data = data[
        data["period_median"].notna()
        & (data["period_median"] > 0)
        & data["Price"].notna()
    ]
    data["price_to_median"] = data["Price"] / data["period_median"]
    data["tier"] = pd.cut(
        data["price_to_median"],
        bins=ratio_bins,
        labels=ratio_labels,
        include_lowest=True,
        right=False,
    )

    tier_counts = (
        data.groupby(["period", "tier"], observed=True)
        .size()
        .unstack(fill_value=0)
        .sort_index()
        .reindex(columns=ratio_labels, fill_value=0)
    )
    if isinstance(tier_counts.index, pd.PeriodIndex):
        tier_counts.index = tier_counts.index.to_timestamp()
    else:
        tier_counts.index = pd.to_datetime(tier_counts.index)

    tier_frac = tier_counts.div(tier_counts.sum(axis=1).replace(0, np.nan), axis=0)

    freq_title = {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly"}.get(freq, str(freq))

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.YlOrRd(np.linspace(0.25, 0.95, len(ratio_labels)))

    n_points = len(tier_frac.index)
    smooth_window = 7
    smooth_poly = 2

    smoothed_last_vals: dict[str, float] = {}
    for i, label in enumerate(ratio_labels):
        y_raw = tier_frac[label].astype(float)
        y_smooth = (
            smooth_series(y_raw, window=smooth_window, poly_order=smooth_poly)
            if n_points >= 5
            else y_raw.values
        )
        ax.plot(tier_frac.index, y_smooth, linewidth=2.5, color=colors[i])
        smoothed_last_vals[label] = (
            float(y_smooth[-1]) if len(y_smooth) else float("nan")
        )

    # Direct labels at the right edge
    last_x = tier_frac.index.max()
    if pd.notna(last_x):
        if freq == "Y":
            x_right = pd.Timestamp("2027-12-31")
        else:
            pad_days = 180 if freq in {"Q", "Y"} else 45
            x_right = last_x + pd.Timedelta(days=pad_days)

        ax.set_xlim(tier_frac.index.min(), x_right)

        last_vals = smoothed_last_vals or {
            lbl: float(tier_frac[lbl].iloc[-1]) for lbl in ratio_labels
        }
        ordered = sorted(last_vals.items(), key=lambda kv: kv[1])
        offsets = np.linspace(-28, 28, len(ordered)) if len(ordered) > 1 else [0]
        offset_map = {lbl: offsets[i] for i, (lbl, _v) in enumerate(ordered)}

        for i, label in enumerate(ratio_labels):
            y = last_vals[label]
            ax.annotate(
                label,
                xy=(x_right, y),
                xytext=(-8, offset_map.get(label, 0)),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=fs["legend"],
                color=colors[i],
                clip_on=False,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
            )

    ax.set_title(
        f"Second-Hand Sales Mix by Relative Price Tier\n"
        f"(Price / {freq_title.lower()} national median; {freq_title} aggregation)",
        fontsize=fs["title"],
    )
    ax.set_xlabel("Date", fontsize=fs["label"])
    ax.set_ylabel("Fraction of sales", fontsize=fs["label"])
    # Don't force 0–100%: auto-zoom to make changes readable
    max_share = float(np.nanmax(tier_frac.values)) if tier_frac.size else 1.0
    upper = min(1.0, max_share + 0.03) if max_share > 0 else 1.0
    ax.set_ylim(0, upper)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])
    try:
        from matplotlib.ticker import PercentFormatter

        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    except Exception:
        pass

    return fig


def plot_wealth_distribution_quintiles(
    df: pd.DataFrame, smoothed: bool = False, figsize: tuple = (15, 8)
) -> plt.Figure:
    """
    Plot stacked area chart of wealth distribution by quintile over time.
    When smoothed=True, uses deciles instead of quintiles.

    Args:
        df: DataFrame with property data
        smoothed: When True, aggregate quarterly and use deciles instead of quintiles
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    from .utils import assign_quintiles

    df = df.copy()
    period = "Q" if smoothed else "M"
    df["period"] = df["date_of_sale"].dt.to_period(period)

    if smoothed:
        # Use deciles for smoothed version
        def assign_deciles(prices):
            return pd.qcut(
                prices,
                q=10,
                labels=[f"{i*10}-{(i+1)*10}th percentile" for i in range(10)],
                duplicates="drop",
            )

        df["price_group"] = df.groupby("period")["Price"].transform(assign_deciles)
        title = "Quarterly Distribution of Property Wealth Over Time by Decile"
    else:
        # Use quintiles for non-smoothed version
        df["price_group"] = df.groupby("period")["Price"].transform(
            lambda x: assign_quintiles(x)
        )
        title = "Distribution of Property Wealth Over Time by Quintile"

    # Calculate proportions
    period_values = (
        df.groupby(["period", "price_group"], observed=True)["Price"].sum().unstack()
    )
    total_period = df.groupby("period")["Price"].sum()
    props_period = period_values.div(total_period, axis=0)
    props_period.index = props_period.index.astype(str).map(pd.to_datetime)

    n_groups = len(props_period.columns)
    colors = plt.cm.YlOrRd(np.linspace(0, 1, n_groups))

    fig, ax = plt.subplots(figsize=figsize)
    props_period.plot(kind="area", stacked=True, ax=ax, color=colors)

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Proportion", fontsize=12)
    ax.legend(
        title="Price Range", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10
    )
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    return fig


def plot_wealth_distribution_top_percentiles(
    df: pd.DataFrame, figsize: tuple = (15, 8)
) -> plt.Figure:
    """
    Plot stacked area chart of wealth distribution with ranges: 1-10, 11-20, ..., 81-90, 91-98, 99-100 over time (quarterly).

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    df = df.copy()
    df["period"] = df["date_of_sale"].dt.to_period("Q")

    # Assign percentile ranges: 1-10, 11-20, ..., 81-90, 91-98, 99-100
    def assign_percentile_ranges(prices):
        result = pd.Series(index=prices.index, dtype=object)

        # Calculate quantiles for the ranges
        p10 = prices.quantile(0.10)
        p20 = prices.quantile(0.20)
        p30 = prices.quantile(0.30)
        p40 = prices.quantile(0.40)
        p50 = prices.quantile(0.50)
        p60 = prices.quantile(0.60)
        p70 = prices.quantile(0.70)
        p80 = prices.quantile(0.80)
        p90 = prices.quantile(0.90)
        p98 = prices.quantile(0.98)
        p99 = prices.quantile(0.99)

        # Assign ranges (ensuring no double counting)
        result[prices <= p10] = "1-10th percentile"
        result[(prices > p10) & (prices <= p20)] = "11-20th percentile"
        result[(prices > p20) & (prices <= p30)] = "21-30th percentile"
        result[(prices > p30) & (prices <= p40)] = "31-40th percentile"
        result[(prices > p40) & (prices <= p50)] = "41-50th percentile"
        result[(prices > p50) & (prices <= p60)] = "51-60th percentile"
        result[(prices > p60) & (prices <= p70)] = "61-70th percentile"
        result[(prices > p70) & (prices <= p80)] = "71-80th percentile"
        result[(prices > p80) & (prices <= p90)] = "81-90th percentile"
        result[(prices > p90) & (prices <= p98)] = "91-98th percentile"
        result[prices > p98] = (
            "99-100th percentile"  # Includes everything above 98th percentile
        )

        return result

    df["percentile_range"] = df.groupby("period")["Price"].transform(
        assign_percentile_ranges
    )

    # Calculate proportions
    period_values = (
        df.groupby(["period", "percentile_range"], observed=True)["Price"]
        .sum()
        .unstack()
    )
    total_period = df.groupby("period")["Price"].sum()
    props_period = period_values.div(total_period, axis=0)

    # Order columns correctly
    expected_order = [
        "1-10th percentile",
        "11-20th percentile",
        "21-30th percentile",
        "31-40th percentile",
        "41-50th percentile",
        "51-60th percentile",
        "61-70th percentile",
        "71-80th percentile",
        "81-90th percentile",
        "91-98th percentile",
        "99-100th percentile",
    ]

    # Keep only columns that exist and order them
    cols_to_keep = [col for col in expected_order if col in props_period.columns]
    props_period = props_period[cols_to_keep]
    props_period.index = props_period.index.astype(str).map(pd.to_datetime)

    n_groups = len(props_period.columns)
    colors = plt.cm.YlOrRd(np.linspace(0, 1, n_groups))

    fig, ax = plt.subplots(figsize=figsize)
    props_period.plot(kind="area", stacked=True, ax=ax, color=colors)

    ax.set_title(
        "Quarterly Distribution of Property Wealth by Percentile Range", fontsize=15
    )
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Proportion", fontsize=12)
    ax.legend(
        title="Percentile Range", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9
    )
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    return fig


def plot_decile_bar_chart(
    df: pd.DataFrame,
    figsize: tuple = (12, 6),
    title: str = "Distribution of Property Wealth by Decile",
    ax: Axes | None = None,
    show_stats: bool = True,
) -> plt.Figure | None:
    """
    Plot bar chart of wealth distribution by decile.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    df = df.copy()
    if len(df) == 0:
        print("No data available to plot decile distribution.")
        return None

    # Be robust to ties causing non-unique bin edges.
    df["decile"] = pd.qcut(
        df["Price"],
        q=10,
        labels=[f"D{i}" for i in range(1, 11)],
        duplicates="drop",
    )

    decile_values = df.groupby("decile", observed=True)["Price"].sum()
    total_value = df["Price"].sum()
    decile_proportions = (
        (decile_values / total_value) if total_value else decile_values * 0
    )

    decile_order = [f"D{i}" for i in range(1, 11)]
    decile_proportions = decile_proportions.reindex(decile_order).fillna(0.0)

    colors = YlOrRd(np.linspace(0.2, 0.8, 10))

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(range(1, 11), decile_proportions.values, color=colors)

    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Decile (1 = Bottom 10%, 10 = Top 10%)", fontsize=12)
    ax.set_ylabel("Share of Total Property Value", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)

    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{height:.1%}",
            ha="center",
            va="bottom",
        )

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    plt.tight_layout()

    # Print statistics
    if show_stats:
        top10 = float(decile_proportions.get("D10", 0.0))
        bottom50 = float(decile_proportions.loc["D1":"D5"].sum())
        ratio = (top10 / bottom50) if bottom50 else np.inf

        print("\nWealth Concentration Statistics:")
        print(f"Top 10% share: {top10:.1%}")
        print(f"Bottom 50% share: {bottom50:.1%}")
        print(f"Ratio (Top 10% / Bottom 50%): {ratio:.1f}x")

    return fig if fig is not None else ax.figure


def plot_decile_distribution_by_year(
    df: pd.DataFrame, figsize: tuple = (20, 12)
) -> plt.Figure:
    """
    Plot bar chart of wealth distribution by decile for each year.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    df = df.copy()
    years = sorted(df["year"].unique())

    # Calculate decile proportions for each year
    yearly_deciles = []
    for year in years:
        year_df = df[df["year"] == year].copy()
        if len(year_df) == 0:
            continue

        year_df["decile"] = pd.qcut(
            year_df["Price"],
            q=10,
            labels=[f"D{i}" for i in range(1, 11)],
            duplicates="drop",
        )
        decile_values = year_df.groupby("decile", observed=True)["Price"].sum()
        total_value = year_df["Price"].sum()
        decile_proportions = decile_values / total_value

        for decile in [f"D{i}" for i in range(1, 11)]:
            if decile in decile_proportions.index:
                yearly_deciles.append(
                    {
                        "Year": year,
                        "Decile": decile,
                        "Proportion": decile_proportions[decile],
                    }
                )

    plot_df = pd.DataFrame(yearly_deciles)

    # Create subplots for each year
    n_years = len(years)
    n_cols = min(4, n_years)
    n_rows = (n_years + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_years == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = YlOrRd(np.linspace(0.2, 0.8, 10))

    for idx, year in enumerate(years):
        ax = axes[idx]
        year_data = plot_df[plot_df["Year"] == year]

        if len(year_data) > 0:
            decile_order = [f"D{i}" for i in range(1, 11)]
            year_data_sorted = (
                year_data.set_index("Decile").reindex(decile_order).fillna(0)
            )

            bars = ax.bar(range(1, 11), year_data_sorted["Proportion"], color=colors)
            ax.set_title(f"Year {year}", fontsize=12)
            ax.set_xlabel("Decile", fontsize=10)
            ax.set_ylabel("Share of Value", fontsize=10)
            ax.set_xticks(range(1, 11))
            ax.set_xticklabels(range(1, 11))
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_ylim(0, max(plot_df["Proportion"].max() * 1.1, 0.5))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Hide extra subplots
    for idx in range(len(years), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Distribution of Property Wealth by Decile for Each Year", fontsize=16, y=1.02
    )
    plt.tight_layout()

    return fig


def plot_decile_distribution_by_county(
    df: pd.DataFrame, figsize: tuple = (20, 12)
) -> plt.Figure:
    """
    Plot bar chart of wealth distribution by decile for each county.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    df = df.copy()
    counties = sorted(df["County"].unique())

    # Calculate decile proportions for each county
    county_deciles = []
    for county in counties:
        county_df = df[df["County"] == county].copy()
        if len(county_df) == 0:
            continue

        county_df["decile"] = pd.qcut(
            county_df["Price"],
            q=10,
            labels=[f"D{i}" for i in range(1, 11)],
            duplicates="drop",
        )
        decile_values = county_df.groupby("decile", observed=True)["Price"].sum()
        total_value = county_df["Price"].sum()
        decile_proportions = decile_values / total_value

        for decile in [f"D{i}" for i in range(1, 11)]:
            if decile in decile_proportions.index:
                county_deciles.append(
                    {
                        "County": county,
                        "Decile": decile,
                        "Proportion": decile_proportions[decile],
                    }
                )

    plot_df = pd.DataFrame(county_deciles)

    # Create subplots for each county
    n_counties = len(counties)
    n_cols = min(4, n_counties)
    n_rows = (n_counties + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_counties == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    colors = YlOrRd(np.linspace(0.2, 0.8, 10))

    for idx, county in enumerate(counties):
        ax = axes[idx]
        county_data = plot_df[plot_df["County"] == county]

        if len(county_data) > 0:
            decile_order = [f"D{i}" for i in range(1, 11)]
            county_data_sorted = (
                county_data.set_index("Decile").reindex(decile_order).fillna(0)
            )

            bars = ax.bar(range(1, 11), county_data_sorted["Proportion"], color=colors)
            ax.set_title(county, fontsize=10)
            ax.set_xlabel("Decile", fontsize=8)
            ax.set_ylabel("Share of Value", fontsize=8)
            ax.set_xticks(range(1, 11))
            ax.set_xticklabels(range(1, 11))
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_ylim(0, max(plot_df["Proportion"].max() * 1.1, 0.5))
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Hide extra subplots
    for idx in range(len(counties), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Distribution of Property Wealth by Decile for Each County", fontsize=16, y=1.02
    )
    plt.tight_layout()

    return fig


def plot_top_percentile_distribution(
    df: pd.DataFrame,
    start_percentile: float = 0.80,
    figsize: tuple = (14, 6),
    title: str | None = None,
    ax: Axes | None = None,
) -> plt.Figure | None:
    """
    Plot band (non-cumulative) distribution of property wealth across top percentiles (e.g., 80th-100th).
    Bands are defined by quantile bins, so counts per band are roughly equal; bar heights show value share per band.

    Args:
        df: DataFrame with property data
        start_percentile: Lower bound percentile (0-1 range)
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    lower = max(0.0, min(start_percentile, 0.99))
    # 1%-wide percentile rank bins from lower to 100% (robust to float rounding)
    steps = int(round((1.0 - lower) / 0.01))
    edges = [lower + i * 0.01 for i in range(steps + 1)]
    if edges[-1] < 1.0:
        edges.append(1.0)
    edges = np.array(edges)

    labels = [
        f"{int(edges[i]*100)}-{int(edges[i+1]*100)}%" for i in range(len(edges) - 1)
    ]

    df = df.copy()
    n = len(df)
    if n == 0:
        print("No data available to plot percentile distribution.")
        return None
    # Percentile rank to avoid merged bins when quantile edges duplicate due to ties
    df["pct_rank"] = (df["Price"].rank(method="first") - 1) / max(n - 1, 1)

    df["percentile_band"] = pd.cut(
        df["pct_rank"],
        bins=edges,
        labels=labels,
        include_lowest=True,
        right=True,
        duplicates="drop",
    )

    band_values = df.groupby("percentile_band", observed=True)["Price"].sum()
    total_value = df["Price"].sum()
    proportions = band_values / total_value

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    proportions.plot(
        kind="bar", ax=ax, color=plt.cm.YlOrRd(np.linspace(0.4, 0.9, len(proportions)))
    )

    if title is None:
        title = (
            f"Share of Property Wealth by Percentile Band ({int(lower*100)}th-100th)"
        )
    ax.set_title(title)
    ax.set_xlabel("Percentile Band")
    ax.set_ylabel("Share of Total Property Value")
    ax.set_ylim(0, proportions.max() * 1.2 if len(proportions) else 1)
    ax.grid(True, axis="y", alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return fig if fig is not None else ax.figure


def plot_decile_price_multiples(
    df: pd.DataFrame, figsize: tuple = (12, 6)
) -> plt.Figure:
    """
    Plot the price multiple from one decile to the next based on mean prices.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    df = df.copy()
    df["decile"] = pd.qcut(df["Price"], q=10, labels=[f"D{i}" for i in range(1, 11)])

    decile_means = df.groupby("decile", observed=True)["Price"].mean()
    multiples = decile_means[1:].values / decile_means[:-1].values
    labels = [f"D{i+1}/D{i}" for i in range(1, 10)]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(labels, multiples, marker="o", linewidth=2, color="#1f77b4")
    ax.set_title("Price Multiple Between Consecutive Deciles")
    ax.set_xlabel("Decile Ratio")
    ax.set_ylabel("Multiple")
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def plot_price_range_stacked(
    df: pd.DataFrame, by_time: str = "month", figsize: tuple = (15, 6)
) -> plt.Figure:
    """
    Plot stacked area/bar chart of price range proportions.

    Args:
        df: DataFrame with property data
        by_time: 'month' or 'year'
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    from .data_loader import add_price_range

    df = add_price_range(df.copy())

    if by_time == "year":
        props = (
            df.groupby(["year", "price_range"], observed=True)
            .size()
            .unstack(fill_value=0)
            .div(df.groupby("year").size(), axis=0)
        )

        fig, ax = plt.subplots(figsize=figsize)
        props.plot(kind="bar", stacked=True, ax=ax, colormap="YlOrRd")
        ax.set_title("Distribution of Property Prices by Year", fontsize=15)
        ax.set_xlabel("Year", fontsize=12)
        ax.tick_params(axis="x", rotation=45)
    else:
        props = (
            df.groupby(["month_year", "price_range"], observed=True)
            .size()
            .unstack(fill_value=0)
            .div(df.groupby("month_year").size(), axis=0)
        )
        props.index = props.index.astype(str).map(pd.to_datetime)

        fig, ax = plt.subplots(figsize=figsize)
        props.plot(kind="area", stacked=True, ax=ax, colormap="YlOrRd")
        ax.set_title("Distribution of Property Prices Over Time", fontsize=15)
        ax.set_xlabel("Date", fontsize=12)
        plt.gcf().autofmt_xdate()

    ax.set_ylabel("Proportion", fontsize=12)
    ax.legend(title="Price Range (€)", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    return fig


def plot_kde_by_year(df: pd.DataFrame, figsize: tuple = (12, 6)) -> plt.Figure:
    """
    Plot KDE of price distribution for each year.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    import seaborn as sns

    fig, ax = plt.subplots(figsize=figsize)

    years = sorted(df["year"].unique())
    colors = plt.cm.YlOrRd(np.linspace(0.1, 0.9, len(years)))

    for year, color in zip(years, colors):
        year_data = df[df["year"] == year]["Price"]
        sns.kdeplot(
            data=year_data,
            label=str(year),
            bw_adjust=1.5,
            log_scale=True,
            color=color,
            ax=ax,
        )

    ax.set_title("Distribution of Property Prices by Year")
    ax.set_xlabel("Price (€)", fontsize=15)
    ax.set_xlim(5e3, 5e6)
    ax.set_ylabel("Density")
    ax.legend(title="Year")
    ax.grid(True)

    plt.tight_layout()
    return fig


def plot_joyplot(df: pd.DataFrame, price_min: float = 1e5, price_max: float = 1e6):
    """
    Plot joyplot of price distributions by year.

    Args:
        df: DataFrame with property data
        price_min: Minimum price to include
        price_max: Maximum price to include

    Returns:
        matplotlib Figure
    """
    try:
        import joypy
    except ImportError:
        print("joypy not installed. Install with: pip install joypy")
        return None

    fig, axes = joypy.joyplot(
        data=df[df["Price"].between(price_min, price_max)],
        by="year",
        column="Price",
        colormap=plt.cm.YlOrRd,
        title="Distribution of Property Prices by Year",
        labels=sorted(df["year"].unique()),
        range_style="all",
        tails=0.1,
        overlap=0.7,
        grid=True,
        figsize=(15, 15),
    )

    plt.xlabel("Price (€)")
    return fig


def plot_price_index_returns(
    df: pd.DataFrame,
    percentiles: list = [0.05, 0.50, 0.95],
    figsize: tuple = (20, 16),
    title_suffix: str | None = None,
    freq: str = "Q",
    font_sizes: dict | None = None,
) -> plt.Figure:
    """
    Plot price index and absolute returns by percentile.

    Args:
        df: DataFrame with property data
        percentiles: List of percentile values
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    fs = {
        "title": 18,
        "label": 14,
        "tick": 12,
        "legend": 12,
        "legend_title": 12,
    }
    if font_sizes:
        fs.update(font_sizes)

    period_percentiles = calculate_period_percentiles(df, percentiles, freq=freq)

    # Calculate relative prices (indexed to first month = 100)
    relative_prices = period_percentiles.div(period_percentiles.iloc[0]) * 100

    # Calculate absolute returns
    absolute_returns = period_percentiles.subtract(period_percentiles.iloc[0])

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    labels = [f"{int(p*100)}th percentile" for p in percentiles]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)

    title_extra = f" ({title_suffix})" if title_suffix else ""
    period_label = "Quarter" if freq.upper().startswith("Q") else "Period"

    # Plot relative prices
    for i, column in enumerate(relative_prices.columns):
        ax1.plot(
            relative_prices.index,
            relative_prices[column],
            color=colors[i],
            linewidth=2,
            label=labels[i],
        )

    ax1.set_title(
        f"Price Index (First {period_label} = 100){title_extra}", fontsize=fs["title"]
    )
    ax1.set_xlabel("Date", fontsize=fs["label"])
    ax1.set_ylabel("Price Index", fontsize=fs["label"])
    ax1.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax1.tick_params(axis="y", labelsize=fs["tick"])
    ax1.grid(True)
    ax1.legend(
        loc="upper left", fontsize=fs["legend"], title_fontsize=fs["legend_title"]
    )
    ax1.axhline(y=100, color="gray", linestyle="--", alpha=0.5)

    # Plot absolute returns
    for i, column in enumerate(absolute_returns.columns):
        ax2.plot(
            absolute_returns.index,
            absolute_returns[column] / 1_000,
            color=colors[i],
            linewidth=2,
            label=labels[i],
        )

    ax2.set_title(
        f"Cumulative Absolute Returns by Price Percentile{title_extra}",
        fontsize=fs["title"],
    )
    ax2.set_xlabel("Date", fontsize=fs["label"])
    ax2.set_ylabel("Absolute Return (Thousands €)", fontsize=fs["label"])
    ax2.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax2.tick_params(axis="y", labelsize=fs["tick"])
    ax2.grid(True)
    ax2.legend(
        loc="upper left", fontsize=fs["legend"], title_fontsize=fs["legend_title"]
    )

    plt.tight_layout()

    # Print summary
    print(f"\nPrice index changes from first {period_label.lower()} (100) to last:")
    for percentile, value in relative_prices.iloc[-1].items():
        print(f"{percentile}: {value:.1f}")

    return fig


def plot_county_mean_prices(df: pd.DataFrame, figsize: tuple = (15, 6)) -> plt.Figure:
    """
    Plot bar chart of mean prices by county.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    county_means = (
        df.groupby("County")["Price"].mean().sort_values(ascending=False).round(2)
    )

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(range(len(county_means)), county_means.values, color="#FF6B6B")

    ax.set_title("Mean Property Price by County")
    ax.set_xlabel("County")
    ax.set_ylabel("Mean Price (€)")
    ax.set_xticks(range(len(county_means)))
    ax.set_xticklabels(county_means.index, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: format(int(x), ",")))

    plt.tight_layout()

    print("\nMean Prices by County:")
    for county, mean_price in county_means.items():
        print(f"{county}: €{mean_price:,.2f}")

    return fig


def plot_county_gini(df: pd.DataFrame, figsize: tuple = (15, 6)) -> plt.Figure:
    """
    Plot Gini coefficient by county.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    gini_coefficients = {}
    for county in df["County"].unique():
        county_prices = df[df["County"] == county]["Price"].values
        gini_coefficients[county] = gini_coefficient(county_prices)

    gini_series = pd.Series(gini_coefficients).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(range(len(gini_series)), gini_series.values, color="#2E86C1")

    ax.set_title("Property Price Inequality (Gini Coefficient) by County")
    ax.set_xlabel("County")
    ax.set_ylabel("Gini Coefficient")
    ax.set_xticks(range(len(gini_series)))
    ax.set_xticklabels(gini_series.index, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    # Add value labels
    for i, v in enumerate(gini_series):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", rotation=0)

    ax.set_ylim(0, max(gini_series.values) * 1.1)

    plt.tight_layout()

    print("\nGini Coefficients by County:")
    for county, gini_val in gini_series.items():
        print(f"{county}: {gini_val:.3f}")

    return fig


def plot_county_cumulative_value(
    df: pd.DataFrame,
    counties: list | None = None,
    percentile_step: int = 5,
    col_wrap: int = 4,
    figsize: tuple = (16, 12),
):
    """
    Plot cumulative property value share across price percentiles for each county.

    Args:
        df: DataFrame with property data
        counties: Optional list of counties; defaults to all counties
        percentile_step: Step size for percentile grid (e.g., 5 for 5th percentile)
        col_wrap: Number of columns in facet grid
        figsize: Figure size tuple

    Returns:
        seaborn FacetGrid
    """
    import seaborn as sns
    from .utils import lorenz_curve

    county_list = counties or sorted(df["County"].unique())
    percentiles = np.arange(0, 100 + percentile_step, percentile_step)
    frames = []

    for county in county_list:
        prices = df[df["County"] == county]["Price"].values
        if len(prices) == 0:
            continue
        pop_points, lorenz_points = lorenz_curve(prices)
        cum_values = np.interp(percentiles / 100, pop_points, lorenz_points)
        frames.append(
            pd.DataFrame(
                {
                    "County": county,
                    "Percentile": percentiles,
                    "CumulativeValueShare": cum_values,
                }
            )
        )

    if not frames:
        return None

    plot_df = pd.concat(frames, ignore_index=True)
    panel_height = figsize[1] / max(col_wrap, 1)
    g = sns.relplot(
        data=plot_df,
        x="Percentile",
        y="CumulativeValueShare",
        kind="line",
        col="County",
        col_wrap=col_wrap,
        facet_kws={"sharey": True, "sharex": True},
        height=panel_height,
        aspect=1.2,
    )
    g.set_titles("{col_name}")
    g.set_axis_labels("Price Percentile", "Cumulative Share of Value")
    for ax in g.axes.flatten():
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    g.fig.suptitle("Cumulative Property Value by County and Price Percentile", y=1.02)
    plt.tight_layout()
    return g


def plot_lorenz_comparison(
    df: pd.DataFrame, counties: list = ["Dublin", "Meath"], figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot Lorenz curve comparison between counties.

    Args:
        df: DataFrame with property data
        counties: List of county names to compare
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = ["b", "g", "r", "c", "m", "y"]

    for i, county in enumerate(counties):
        prices = df[df["County"] == county]["Price"].values
        gini = gini_coefficient(prices)
        pop_points, lorenz_points = lorenz_curve(prices)
        ax.plot(
            pop_points,
            lorenz_points,
            f"{colors[i % len(colors)]}-",
            label=f"{county} (Gini = {gini:.3f})",
        )

    ax.plot([0, 1], [0, 1], "r--", label="Perfect Equality")
    ax.set_title("Lorenz Curves Comparison")
    ax.set_xlabel("Cumulative Proportion of Properties")
    ax.set_ylabel("Cumulative Proportion of Total Value")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    return fig


def plot_monthly_gini(df: pd.DataFrame, figsize: tuple = (15, 8)) -> plt.Figure:
    """
    Plot Gini coefficient over time.

    Args:
        df: DataFrame with property data
        figsize: Figure size tuple

    Returns:
        matplotlib Figure
    """
    from .utils import gini_mad

    monthly_gini = (
        df.groupby(df["date_of_sale"].dt.to_period("M"))
        .agg({"Price": lambda x: gini_mad(x.values)})
        .reset_index()
    )

    monthly_gini["date_of_sale"] = (
        monthly_gini["date_of_sale"].astype(str).map(pd.to_datetime)
    )

    smoothed_gini = smooth_series(monthly_gini["Price"])

    fig, ax = plt.subplots(figsize=figsize)

    # Plot raw data
    ax.plot(
        monthly_gini["date_of_sale"],
        monthly_gini["Price"],
        color="purple",
        linewidth=1,
        alpha=0.3,
        label="Monthly",
    )

    # Plot smoothed data
    ax.plot(
        monthly_gini["date_of_sale"],
        smoothed_gini,
        color="purple",
        linewidth=2.5,
        label="Smoothed",
    )

    ax.set_title("Monthly Gini Coefficient of House Prices Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Gini Coefficient")
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)

    mean_gini = monthly_gini["Price"].mean()
    ax.axhline(
        y=mean_gini,
        color="gray",
        linestyle="--",
        alpha=0.5,
        label=f"Mean: {mean_gini:.3f}",
    )

    ax.legend()
    plt.tight_layout()

    print("\nGini Coefficient Summary:")
    print(f"Mean: {monthly_gini['Price'].mean():.3f}")
    print(f"Median: {monthly_gini['Price'].median():.3f}")
    print(f"Min: {monthly_gini['Price'].min():.3f}")
    print(f"Max: {monthly_gini['Price'].max():.3f}")

    return fig
