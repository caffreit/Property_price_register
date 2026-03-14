"""Price and county analysis for Property Price Register."""

import pandas as pd
import matplotlib.pyplot as plt

from .data_loader import load_ppr_data
from .visualization import (
    plot_time_series,
    plot_time_series_counts,
    plot_time_series_sales_value,
    plot_time_series_mean_median_price,
    plot_monthly_seasonality,
    plot_price_distribution_over_time,
    plot_secondhand_sales_by_relative_price_tier,
    plot_secondhand_sales_fraction_by_relative_price_tier,
    plot_wealth_distribution_quintiles,
    plot_wealth_distribution_top_percentiles,
    plot_decile_bar_chart,
    plot_decile_distribution_by_year,
    plot_top_percentile_distribution,
    plot_decile_price_multiples,
    plot_price_range_stacked,
    plot_kde_by_year,
    plot_joyplot,
    plot_price_index_returns,
    plot_county_mean_prices,
    plot_county_gini,
    plot_lorenz_comparison,
    plot_monthly_gini,
    plot_county_cumulative_value,
    plot_decile_distribution_by_county,
)


def run_price_analysis(df: pd.DataFrame, save_plots: bool = False, output_dir: str = "plots"):
    """
    Run all price-related analyses.
    
    Args:
        df: DataFrame with property data
        save_plots: Whether to save plots to files
        output_dir: Directory to save plots
    """
    if save_plots:
        import os
        os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("PROPERTY PRICE REGISTER - PRICE ANALYSIS")
    print("=" * 60)
    
    # Basic statistics
    print(f"\nTotal records: {len(df):,}")
    print(f"Date range: {df['date_of_sale'].min().date()} to {df['date_of_sale'].max().date()}")
    print(f"Price range: €{df['Price'].min():,.0f} to €{df['Price'].max():,.0f}")
    print(f"Mean price: €{df['Price'].mean():,.0f}")
    print(f"Median price: €{df['Price'].median():,.0f}")
    
    # 1. Time series - monthly, quarterly, yearly
    print("\n--- Time Series Analysis ---")
    for freq in ['M', 'Q', 'Y']:
        ts_style = (
            {"figsize": (11, 8), "font_sizes": {"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14}}
            if freq == "Y"
            else {}
        )
        # For yearly output, prefer separate single-panel plots (avoid combined subplot figure)
        if freq != "Y":
            fig = plot_time_series(df, freq=freq)
            if save_plots:
                fig.savefig(
                    f"{output_dir}/time_series_{freq}.png", dpi=150, bbox_inches="tight"
                )
            plt.close(fig)

        # Save each subplot as its own figure
        fig = plot_time_series_counts(df, freq=freq, **ts_style)
        if save_plots:
            fig.savefig(
                f"{output_dir}/time_series_{freq}_counts.png",
                dpi=150,
                bbox_inches="tight",
            )
        plt.close(fig)

        fig = plot_time_series_sales_value(df, freq=freq, **ts_style)
        if save_plots:
            fig.savefig(
                f"{output_dir}/time_series_{freq}_sales_value.png",
                dpi=150,
                bbox_inches="tight",
            )
        plt.close(fig)

        fig = plot_time_series_mean_median_price(df, freq=freq, **ts_style)
        if save_plots:
            fig.savefig(
                f"{output_dir}/time_series_{freq}_mean_median_price.png",
                dpi=150,
                bbox_inches="tight",
            )
        plt.close(fig)

    # 1b. Seasonality
    print("\n--- Monthly Seasonality (Counts, Value, Mean Price) ---")
    fig = plot_monthly_seasonality(df)
    if save_plots:
        fig.savefig(f"{output_dir}/seasonality_monthly.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 1c. Second-hand sales by relative price tier (national median per period)
    print("\n--- Second-Hand Sales by Relative Price Tier ---")
    fig = plot_secondhand_sales_by_relative_price_tier(
        df,
        freq="Y",
        font_sizes={"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14},
    )
    if save_plots:
        fig.savefig(
            f"{output_dir}/secondhand_sales_relative_tiers_Y.png",
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)

    print("\n--- Second-Hand Sales Mix by Relative Price Tier ---")
    fig = plot_secondhand_sales_fraction_by_relative_price_tier(
        df,
        freq="Y",
        font_sizes={"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14},
    )
    if save_plots:
        fig.savefig(
            f"{output_dir}/secondhand_sales_relative_tiers_Y_fraction.png",
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)
    
    # 2. Price distribution over time
    print("\n--- Price Distribution Over Time ---")
    fig = plot_price_distribution_over_time(df)
    if save_plots:
        fig.savefig(f"{output_dir}/price_distribution.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Quarterly version (single plot) with larger fonts
    fig = plot_price_distribution_over_time(
        df,
        freq="Q",
        figsize=(14, 8),
        font_sizes={
            "title": 18,
            "label": 16,
            "tick": 14,
            "legend": 14,
            "legend_title": 14,
        },
    )
    if save_plots:
        fig.savefig(
            f"{output_dir}/price_distribution_Q.png", dpi=150, bbox_inches="tight"
        )
    plt.close(fig)
    
    # 3. Wealth distribution by quintile
    print("\n--- Wealth Distribution by Quintile ---")
    fig = plot_wealth_distribution_quintiles(df, smoothed=False)
    if save_plots:
        fig.savefig(f"{output_dir}/quintile_distribution.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    fig = plot_wealth_distribution_quintiles(df, smoothed=True)
    if save_plots:
        fig.savefig(f"{output_dir}/quintile_distribution_smoothed.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Quarterly distribution with top deciles (D9 and D10)
    print("\n--- Quarterly Wealth Distribution by Top Deciles ---")
    fig = plot_wealth_distribution_top_percentiles(df)
    if fig and save_plots:
        fig.savefig(f"{output_dir}/quintile_distribution_top_percentiles.png", dpi=150, bbox_inches='tight')
    if fig:
        plt.close(fig)
    
    # 4. Decile distribution
    print("\n--- Wealth Distribution by Decile ---")
    fig = plot_decile_bar_chart(df)
    if fig and save_plots:
        fig.savefig(f"{output_dir}/decile_distribution.png", dpi=150, bbox_inches='tight')
    if fig:
        plt.close(fig)
    
    # Decile distribution by year
    print("\n--- Wealth Distribution by Decile for Each Year ---")
    fig = plot_decile_distribution_by_year(df)
    if save_plots:
        fig.savefig(f"{output_dir}/decile_distribution_by_year.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    print("\n--- Wealth Distribution (80th-100th Percentiles) ---")
    fig = plot_top_percentile_distribution(df, start_percentile=0.80)
    if fig and save_plots:
        fig.savefig(f"{output_dir}/percentile_distribution_top20.png", dpi=150, bbox_inches='tight')
    if fig:
        plt.close(fig)

    # Requested: repeat the two distribution plots for specific years
    selected_years = [2010, 2015, 2020, 2025]

    print("\n--- Wealth Distribution by Decile (Selected Years) ---")
    for year in selected_years:
        year_df = df[df["year"] == year]
        print(f"Year {year}: {len(year_df):,} records")
        fig = plot_decile_bar_chart(
            year_df,
            title=f"Distribution of Property Wealth by Decile (Year {year})",
            show_stats=False,
        )
        if fig and save_plots:
            fig.savefig(
                f"{output_dir}/decile_distribution_{year}.png",
                dpi=150,
                bbox_inches="tight",
            )
        if fig:
            plt.close(fig)

    print("\n--- Wealth Distribution (80th-100th Percentiles, Selected Years) ---")
    for year in selected_years:
        year_df = df[df["year"] == year]
        print(f"Year {year}: {len(year_df):,} records")
        fig = plot_top_percentile_distribution(
            year_df,
            start_percentile=0.80,
            title=f"Share of Property Wealth by Percentile Band (80th-100th) (Year {year})",
        )
        if fig and save_plots:
            fig.savefig(
                f"{output_dir}/percentile_distribution_top20_{year}.png",
                dpi=150,
                bbox_inches="tight",
            )
        if fig:
            plt.close(fig)

    print("\n--- Price Multiples Between Deciles ---")
    fig = plot_decile_price_multiples(df)
    if save_plots:
        fig.savefig(f"{output_dir}/decile_price_multiples.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 5. Price range stacked charts
    print("\n--- Price Range Distribution ---")
    fig = plot_price_range_stacked(df, by_time='year')
    if save_plots:
        fig.savefig(f"{output_dir}/price_range_yearly.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    fig = plot_price_range_stacked(df, by_time='month')
    if save_plots:
        fig.savefig(f"{output_dir}/price_range_monthly.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 6. KDE by year
    print("\n--- Price Distribution by Year (KDE) ---")
    fig = plot_kde_by_year(df)
    if save_plots:
        fig.savefig(f"{output_dir}/kde_by_year.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 7. Joy plot
    print("\n--- Price Distribution by Year (Joy Plot) ---")
    fig = plot_joyplot(df)
    if fig and save_plots:
        fig.savefig(f"{output_dir}/joyplot.png", dpi=150, bbox_inches='tight')
    if fig:
        plt.close(fig)
    
    # 8. Price index and returns
    print("\n--- Price Index and Returns ---")
    fig = plot_price_index_returns(df)
    if save_plots:
        fig.savefig(f"{output_dir}/price_index_returns.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 9. Monthly Gini over time
    print("\n--- Gini Coefficient Over Time ---")
    fig = plot_monthly_gini(df)
    if save_plots:
        fig.savefig(f"{output_dir}/gini_over_time.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


def run_county_analysis(df: pd.DataFrame, save_plots: bool = False, output_dir: str = "plots"):
    """
    Run county-level analyses.
    
    Args:
        df: DataFrame with property data
        save_plots: Whether to save plots to files
        output_dir: Directory to save plots
    """
    if save_plots:
        import os
        os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("PROPERTY PRICE REGISTER - COUNTY ANALYSIS")
    print("=" * 60)
    
    # 1. Mean prices by county
    print("\n--- Mean Prices by County ---")
    fig = plot_county_mean_prices(df)
    if save_plots:
        fig.savefig(f"{output_dir}/county_mean_prices.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 2. Price range distribution by county
    print("\n--- Price Distribution by County ---")
    from .data_loader import add_price_range
    df_with_range = add_price_range(df.copy())
    
    # Get county order by mean price
    county_order = df.groupby('County')['Price'].mean().sort_values(ascending=False).index
    
    props = (df_with_range.groupby(['County', 'price_range'], observed=True)
             .size()
             .unstack(fill_value=0)
             .div(df_with_range.groupby('County').size(), axis=0))
    props = props.reindex(county_order)
    
    fig, ax = plt.subplots(figsize=(15, 6))
    props.plot(kind='bar', stacked=True, ax=ax, colormap='YlOrRd')
    ax.set_title('Distribution of Property Prices by County')
    ax.set_xlabel('County')
    ax.set_ylabel('Proportion')
    ax.legend(title='Price Range (€)', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, axis='y')
    ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    
    if save_plots:
        fig.savefig(f"{output_dir}/county_price_distribution.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 3. Gini by county
    print("\n--- Gini Coefficient by County ---")
    fig = plot_county_gini(df)
    if save_plots:
        fig.savefig(f"{output_dir}/county_gini.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 4. County cumulative value by percentile
    print("\n--- Cumulative Property Value by County and Percentile ---")
    g = plot_county_cumulative_value(df)
    if g and save_plots:
        g.savefig(f"{output_dir}/county_cumulative_value.png", dpi=150, bbox_inches='tight')
    if g:
        plt.close(g.fig)
    
    # 4. Decile distribution by county
    print("\n--- Wealth Distribution by Decile for Each County ---")
    fig = plot_decile_distribution_by_county(df)
    if save_plots:
        fig.savefig(f"{output_dir}/decile_distribution_by_county.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # 5. Lorenz curve comparison
    print("\n--- Lorenz Curve Comparison (Dublin vs Meath) ---")
    fig = plot_lorenz_comparison(df, counties=['Dublin', 'Meath'])
    if save_plots:
        fig.savefig(f"{output_dir}/lorenz_comparison.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    # Load data
    df = load_ppr_data()
    
    # Run analyses
    run_price_analysis(df, save_plots=False)
    run_county_analysis(df, save_plots=False)

