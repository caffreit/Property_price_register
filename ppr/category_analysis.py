"""Analysis by property categories (VAT, Description, Size, etc.)."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from .data_loader import load_ppr_data
from .visualization import plot_price_index_returns
from .utils import calculate_monthly_percentiles


def print_category_summary(df: pd.DataFrame, category_col: str):
    """
    Print summary statistics for a categorical column.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
    """
    print(f"\n{'='*60}")
    print(f"Summary for: {category_col}")
    print('='*60)
    
    for value in df[category_col].unique():
        subset = df[df[category_col] == value]
        print(f"\n{value}:")
        print(f"  Count: {len(subset):,}")
        print(f"  Mean Price: €{subset['Price'].mean():,.0f}")
        print(f"  Median Price: €{subset['Price'].median():,.0f}")


def plot_category_trends(
    df: pd.DataFrame,
    category_col: str,
    figsize: tuple = (20, 6),
    categories: list[str] | None = None,
    log_scale: bool = False,
):
    """
    Plot time series of sales counts and values by category.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        figsize: Figure size tuple
        
    Returns:
        matplotlib Figure
    """
    data = df if categories is None else df[df[category_col].isin(categories)]

    # Create monthly aggregations by category
    monthly_counts = data.groupby(
        [data['date_of_sale'].dt.to_period('M'), category_col]
    ).size().unstack(fill_value=0)
    
    monthly_sales = data.groupby(
        [data['date_of_sale'].dt.to_period('M'), category_col]
    )['Price'].sum().unstack(fill_value=0)

    if log_scale:
        monthly_counts = monthly_counts.replace(0, np.nan)
        monthly_sales = monthly_sales.replace(0, np.nan)
    
    # Convert period index to datetime
    monthly_counts.index = monthly_counts.index.astype(str).map(pd.to_datetime)
    monthly_sales.index = monthly_sales.index.astype(str).map(pd.to_datetime)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot counts
    for category in monthly_counts.columns:
        ax1.plot(monthly_counts.index, monthly_counts[category], 
                 label=category, linewidth=2)
    
    ax1.set_title(f'Number of Property Sales per Month\nby {category_col}')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Number of Sales')
    ax1.grid(True, alpha=0.3)
    if log_scale:
        ax1.set_yscale('log')
    ax1.legend(title=category_col, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    # Plot sales values
    for category in monthly_sales.columns:
        ax2.plot(monthly_sales.index, monthly_sales[category] / 1_000_000, 
                 label=category, linewidth=2)
    
    ax2.set_title(f'Total Value of Property Sales per Month\nby {category_col}')
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Total Sales (Millions €)')
    ax2.grid(True, alpha=0.3)
    if log_scale:
        ax2.set_yscale('log')
    ax2.legend(title=category_col, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()
    
    # Print summary statistics
    print(f"\nSummary Statistics for {category_col}:")
    for category in monthly_counts.columns:
        total_count = monthly_counts[category].sum()
        total_value = monthly_sales[category].sum() / 1_000_000
        avg_value = (total_value / total_count * 1000) if total_count > 0 else 0
        print(f"\n{category}:")
        print(f"  Total number of sales: {total_count:,.0f}")
        print(f"  Total value (Millions €): {total_value:,.0f}M")
        print(f"  Average value per sale (Thousands €): {avg_value:,.0f}k")
    
    return fig


def plot_annual_by_category(
    df: pd.DataFrame,
    category_col: str,
    figsize: tuple = (11, 10),
    categories: list[str] | None = None,
    log_scale: bool = False,
    font_sizes: dict | None = None,
):
    """
    Plot annual sales counts and values by category.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        figsize: Figure size tuple
        
    Returns:
        matplotlib Figure
    """
    fs = {"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14}
    if font_sizes:
        fs.update(font_sizes)

    # Get categories
    if categories is None:
        top_categories = df[category_col].value_counts().head(5).index.tolist()
        df_filtered = df[df[category_col].isin(top_categories)]
    else:
        df_filtered = df[df[category_col].isin(categories)]
    
    # Create annual aggregations
    annual_counts = df_filtered.groupby(
        [df_filtered['date_of_sale'].dt.to_period('Y'), category_col]
    ).size().unstack(fill_value=0)
    
    annual_sales = df_filtered.groupby(
        [df_filtered['date_of_sale'].dt.to_period('Y'), category_col]
    )['Price'].sum().unstack(fill_value=0)

    if log_scale:
        annual_counts = annual_counts.replace(0, np.nan)
        annual_sales = annual_sales.replace(0, np.nan)
    
    # Convert period index to datetime
    annual_counts.index = annual_counts.index.astype(str).map(pd.to_datetime)
    annual_sales.index = annual_sales.index.astype(str).map(pd.to_datetime)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
    
    # Plot counts
    for category in annual_counts.columns:
        ax1.plot(annual_counts.index, annual_counts[category], 
                 linewidth=2, marker='o', label=category)
    
    ax1.set_title(f'Number of Property Sales per Year by {category_col}', fontsize=fs["title"])
    ax1.set_xlabel('Year', fontsize=fs["label"])
    ax1.set_ylabel('Number of Sales', fontsize=fs["label"])
    ax1.grid(True, alpha=0.3)
    if log_scale:
        ax1.set_yscale('log')
    ax1.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax1.tick_params(axis="y", labelsize=fs["tick"])
    ax1.legend(
        title=category_col,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax1.transAxes,
        fontsize=fs["legend"],
        title_fontsize=fs["legend_title"],
        frameon=True,
    )
    
    # Plot sales values
    for category in annual_sales.columns:
        ax2.plot(annual_sales.index, annual_sales[category] / 1_000_000,
                 linewidth=2, marker='o', label=category)
    
    ax2.set_title(f'Total Value of Property Sales per Year by {category_col}', fontsize=fs["title"])
    ax2.set_xlabel('Year', fontsize=fs["label"])
    ax2.set_ylabel('Total Sales (Millions €)', fontsize=fs["label"])
    ax2.grid(True, alpha=0.3)
    if log_scale:
        ax2.set_yscale('log')
    ax2.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax2.tick_params(axis="y", labelsize=fs["tick"])
    ax2.legend(
        title=category_col,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax2.transAxes,
        fontsize=fs["legend"],
        title_fontsize=fs["legend_title"],
        frameon=True,
    )
    
    plt.tight_layout()
    return fig


def plot_annual_counts_by_category(
    df: pd.DataFrame,
    category_col: str,
    figsize: tuple = (11, 8),
    categories: list[str] | None = None,
    log_scale: bool = False,
    font_sizes: dict | None = None,
):
    """Plot annual sales counts by category (single plot)."""
    fs = {"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14}
    if font_sizes:
        fs.update(font_sizes)

    data = df if categories is None else df[df[category_col].isin(categories)]
    annual_counts = (
        data.groupby([data["date_of_sale"].dt.to_period("Y"), category_col])
        .size()
        .unstack(fill_value=0)
    )
    if log_scale:
        annual_counts = annual_counts.replace(0, np.nan)
    annual_counts.index = annual_counts.index.astype(str).map(pd.to_datetime)

    fig, ax = plt.subplots(figsize=figsize)
    for category in annual_counts.columns:
        ax.plot(annual_counts.index, annual_counts[category], linewidth=2, marker="o")

    ax.set_title(
        f"Number of Property Sales per Year by {category_col}", fontsize=fs["title"]
    )
    ax.set_xlabel("Year", fontsize=fs["label"])
    ax.set_ylabel("Number of Sales", fontsize=fs["label"])
    ax.grid(True, alpha=0.3)
    if log_scale:
        ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])
    ax.legend(
        annual_counts.columns.tolist(),
        title=category_col,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax.transAxes,
        fontsize=fs["legend"],
        title_fontsize=fs["legend_title"],
        frameon=True,
    )

    plt.tight_layout()
    return fig


def plot_annual_value_by_category(
    df: pd.DataFrame,
    category_col: str,
    figsize: tuple = (11, 8),
    categories: list[str] | None = None,
    log_scale: bool = False,
    font_sizes: dict | None = None,
):
    """Plot annual total sales value by category (single plot)."""
    fs = {"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14}
    if font_sizes:
        fs.update(font_sizes)

    data = df if categories is None else df[df[category_col].isin(categories)]
    annual_sales = (
        data.groupby([data["date_of_sale"].dt.to_period("Y"), category_col])["Price"]
        .sum()
        .unstack(fill_value=0)
    )
    if log_scale:
        annual_sales = annual_sales.replace(0, np.nan)
    annual_sales.index = annual_sales.index.astype(str).map(pd.to_datetime)

    fig, ax = plt.subplots(figsize=figsize)
    for category in annual_sales.columns:
        ax.plot(
            annual_sales.index,
            annual_sales[category] / 1_000_000,
            linewidth=2,
            marker="o",
        )

    ax.set_title(
        f"Total Value of Property Sales per Year by {category_col}", fontsize=fs["title"]
    )
    ax.set_xlabel("Year", fontsize=fs["label"])
    ax.set_ylabel("Total Sales (Millions €)", fontsize=fs["label"])
    ax.grid(True, alpha=0.3)
    if log_scale:
        ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=45, labelsize=fs["tick"])
    ax.tick_params(axis="y", labelsize=fs["tick"])
    ax.legend(
        annual_sales.columns.tolist(),
        title=category_col,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        bbox_transform=ax.transAxes,
        fontsize=fs["legend"],
        title_fontsize=fs["legend_title"],
        frameon=True,
    )

    plt.tight_layout()
    return fig


def plot_category_proportions(
    df: pd.DataFrame, 
    category_col: str, 
    by_count: bool = True,
    figsize: tuple = (18, 6)
):
    """
    Plot stacked bar chart of category proportions by year.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        by_count: If True, proportion by count; if False, by value
        figsize: Figure size tuple
        
    Returns:
        matplotlib Figure
    """
    # Get top categories
    top_categories = df[category_col].value_counts().head(5).index.tolist()
    df_filtered = df[df[category_col].isin(top_categories)]
    
    if by_count:
        props = (df_filtered.groupby(['year', category_col])
                 .size()
                 .unstack(fill_value=0)
                 .div(df_filtered.groupby('year').size(), axis=0))
        ylabel = 'Proportion (by count)'
        title_suffix = ''
    else:
        props = (df_filtered.groupby(['year', category_col])['Price']
                 .sum()
                 .unstack(fill_value=0)
                 .div(df_filtered.groupby('year')['Price'].sum(), axis=0))
        ylabel = 'Proportion (by value)'
        title_suffix = ' (by Value)'
    
    fig, ax = plt.subplots(figsize=figsize)
    props.plot(kind='bar', stacked=True, ax=ax, colormap='YlOrRd')
    
    ax.set_title(f'Distribution of {category_col} by Year{title_suffix}', fontsize=15)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend(title=category_col, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, axis='y')
    ax.tick_params(axis='x', rotation=45)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    return fig


def plot_category_fraction_over_time(
    df: pd.DataFrame,
    category_col: str,
    by_value: bool = False,
    categories: list[str] | None = None,
    figsize: tuple = (18, 6)
):
    """
    Plot fraction of sales (count or value) by category over time.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        by_value: If True, use sales value; else, counts
        categories: Optional list of categories to include
        figsize: Figure size tuple
    """
    data = df if categories is None else df[df[category_col].isin(categories)]
    period = data['date_of_sale'].dt.to_period('M')

    if by_value:
        totals = data.groupby(period)['Price'].sum()
        series = data.groupby([period, category_col])['Price'].sum().unstack(fill_value=0)
        ylabel = 'Fraction of Total Sales Value'
        title_suffix = ' (Value)'
    else:
        totals = data.groupby(period).size()
        series = data.groupby([period, category_col]).size().unstack(fill_value=0)
        ylabel = 'Fraction of Sales Count'
        title_suffix = ' (Count)'

    fractions = series.div(totals, axis=0)
    fractions.index = fractions.index.astype(str).map(pd.to_datetime)

    fig, ax = plt.subplots(figsize=figsize)
    for category in fractions.columns:
        ax.plot(fractions.index, fractions[category], linewidth=2, label=category)

    ax.set_title(f'Fraction of Sales by {category_col}{title_suffix}')
    ax.set_xlabel('Date')
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(title=category_col, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    plt.tight_layout()
    return fig


def plot_price_distribution_by_category(
    df: pd.DataFrame, 
    category_col: str,
    figsize: tuple = (20, 8)
):
    """
    Plot monthly price distribution for each category value.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        figsize: Figure size tuple
        
    Returns:
        matplotlib Figure
    """
    # Get top 2 categories
    top_categories = df[category_col].value_counts().head(2).index.tolist()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    for i, cat_value in enumerate(top_categories):
        df_subset = df[df[category_col] == cat_value]
        
        monthly_stats = df_subset.groupby(
            df_subset['date_of_sale'].dt.to_period('M')
        )['Price'].agg([
            'mean', 'std', 'median',
            lambda x: x.quantile(0.25),
            lambda x: x.quantile(0.75),
            lambda x: x.quantile(0.05),
            lambda x: x.quantile(0.95)
        ])
        monthly_stats.columns = ['mean', 'std', 'median', 'q25', 'q75', 'q05', 'q95']
        monthly_stats.index = monthly_stats.index.astype(str).map(pd.to_datetime)
        
        ax = axes[i]
        
        ax.plot(monthly_stats.index, monthly_stats['mean'] / 1_000, 
                'b-', label='Mean', linewidth=2)
        
        ax.fill_between(
            monthly_stats.index,
            monthly_stats['q25'] / 1_000,
            monthly_stats['q75'] / 1_000,
            alpha=0.3, color='blue',
            label='IQR (25-75th percentile)'
        )
        
        ax.fill_between(
            monthly_stats.index,
            monthly_stats['q05'] / 1_000,
            monthly_stats['q95'] / 1_000,
            alpha=0.2, color='gray',
            label='5-95th percentile'
        )
        
        ax.set_title(f'Monthly Price Distribution\n{cat_value}')
        ax.set_xlabel('Year')
        ax.set_ylabel('Price (Thousands €)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        
        # Print summary
        print(f"\nSummary Statistics for {cat_value}:")
        print(f"  Number of properties: {len(df_subset):,}")
        print(f"  Mean price: €{df_subset['Price'].mean()/1000:.0f}k")
        print(f"  Median price: €{df_subset['Price'].median()/1000:.0f}k")
        print(f"  Price range: €{df_subset['Price'].min()/1000:.0f}k - €{df_subset['Price'].max()/1000:.0f}k")
    
    plt.tight_layout()
    return fig


def plot_yearly_price_by_category(
    df: pd.DataFrame,
    category_col: str,
    categories: list[str] | None = None,
    figsize: tuple = (16, 8)
):
    """
    Plot yearly mean and median prices by category.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        categories: Optional list of categories to include
        figsize: Figure size tuple
        
    Returns:
        matplotlib Figure
    """
    if categories is None:
        top_categories = df[category_col].value_counts().head(5).index.tolist()
        df_filtered = df[df[category_col].isin(top_categories)]
    else:
        df_filtered = df[df[category_col].isin(categories)]
    
    # Create annual aggregations
    annual_mean = df_filtered.groupby(
        [df_filtered['date_of_sale'].dt.to_period('Y'), category_col]
    )['Price'].mean().unstack(fill_value=0)
    
    annual_median = df_filtered.groupby(
        [df_filtered['date_of_sale'].dt.to_period('Y'), category_col]
    )['Price'].median().unstack(fill_value=0)
    
    # Convert period index to datetime
    annual_mean.index = annual_mean.index.astype(str).map(pd.to_datetime)
    annual_median.index = annual_median.index.astype(str).map(pd.to_datetime)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize)
    
    # Plot mean prices
    for category in annual_mean.columns:
        ax1.plot(annual_mean.index, annual_mean[category] / 1_000,
                 linewidth=2, marker='o', label=category)
    
    ax1.set_title(f'Mean Property Price per Year by {category_col}')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Mean Price (Thousands €)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(title=category_col, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot median prices
    for category in annual_median.columns:
        ax2.plot(annual_median.index, annual_median[category] / 1_000,
                 linewidth=2, marker='o', label=category)
    
    ax2.set_title(f'Median Property Price per Year by {category_col}')
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Median Price (Thousands €)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(title=category_col, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    return fig


def plot_price_index_by_category(
    df: pd.DataFrame,
    category_col: str,
    category_value: str
):
    """
    Plot price index and returns for a specific category value.
    
    Args:
        df: DataFrame with property data
        category_col: Name of the categorical column
        category_value: Specific value to filter on
        
    Returns:
        matplotlib Figure
    """
    df_subset = df[df[category_col] == category_value]
    print(f"\n--- Price Index for {category_value} ---")
    return plot_price_index_returns(df_subset, title_suffix=category_value)


def analyze_eircode_coverage(df: pd.DataFrame):
    """
    Analyze Eircode coverage over time.
    
    Args:
        df: DataFrame with property data
    """
    print("\n" + "=" * 60)
    print("EIRCODE COVERAGE ANALYSIS")
    print("=" * 60)
    
    print("\nEircode coverage by year:")
    for year in sorted(df['year'].unique()):
        year_df = df[df['year'] == year]
        coverage = len(year_df[year_df['Eircode'].notna()]) / len(year_df) * 100
        print(f"  {year}: {coverage:.1f}%")


def run_category_analysis(df: pd.DataFrame, save_plots: bool = False, output_dir: str = "plots"):
    """
    Run all category-related analyses.
    
    Args:
        df: DataFrame with property data
        save_plots: Whether to save plots to files
        output_dir: Directory to save plots
    """
    if save_plots:
        import os
        os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("PROPERTY PRICE REGISTER - CATEGORY ANALYSIS")
    print("=" * 60)
    
    # Categories to analyze
    categories = ['Not Full Market Price', 'VAT Exclusive', 
                  'Description of Property', 'Property Size Description']
    property_types = [
        'New Dwelling house /Apartment',
        'Second-Hand Dwelling house /Apartment'
    ]
    
    # Print basic category comparisons
    print("\n--- VAT Exclusive Comparison ---")
    print(f"VAT Exclusive = No:  Mean €{df[df['VAT Exclusive'] == 'No']['Price'].mean():,.0f}")
    print(f"VAT Exclusive = Yes: Mean €{df[df['VAT Exclusive'] == 'Yes']['Price'].mean():,.0f}")
    
    print("\n--- Property Description Comparison ---")
    print(f"Second-Hand: Mean €{df[df['Description of Property'] == 'Second-Hand Dwelling house /Apartment']['Price'].mean():,.0f}")
    print(f"New Build:   Mean €{df[df['Description of Property'] == 'New Dwelling house /Apartment']['Price'].mean():,.0f}")
    
    # Eircode coverage
    if 'Eircode' in df.columns:
        analyze_eircode_coverage(df)
    
    # Plot trends for each category
    for category in categories:
        print(f"\n--- {category} Analysis ---")
        log_scale = category in ['Property Size Description']  # Removed 'Description of Property' from log scale
        if category == 'Description of Property':
            # Skip monthly plot for property type - only do other categories
            continue
        else:
            fig = plot_category_trends(df, category, log_scale=log_scale)
        if save_plots:
            safe_name = category.replace(' ', '_').replace('/', '_')
            fig.savefig(f"{output_dir}/trends_{safe_name}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    # Annual by property type (counts and values) - split into separate plots
    print("\n--- Annual Sales by Property Type ---")
    fs = {"title": 18, "label": 16, "tick": 14, "legend": 14, "legend_title": 14}

    fig = plot_annual_counts_by_category(
        df,
        "Description of Property",
        categories=property_types,
        log_scale=False,
        figsize=(11, 8),
        font_sizes=fs,
    )
    if save_plots:
        fig.savefig(
            f"{output_dir}/annual_by_property_type_counts.png",
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)

    fig = plot_annual_value_by_category(
        df,
        "Description of Property",
        categories=property_types,
        log_scale=False,
        figsize=(11, 8),
        font_sizes=fs,
    )
    if save_plots:
        fig.savefig(
            f"{output_dir}/annual_by_property_type_value.png",
            dpi=150,
            bbox_inches="tight",
        )
    plt.close(fig)
    
    # Annual prices by property type
    print("\n--- Annual Prices by Property Type ---")
    fig = plot_yearly_price_by_category(df, 'Description of Property', categories=property_types)
    if save_plots:
        fig.savefig(f"{output_dir}/yearly_price_by_property_type.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Annual prices by property size
    print("\n--- Annual Prices by Property Size ---")
    fig = plot_yearly_price_by_category(df, 'Property Size Description')
    if save_plots:
        fig.savefig(f"{output_dir}/yearly_price_by_property_size.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Proportions by property type
    print("\n--- Property Type Proportions (by count) ---")
    fig = plot_category_proportions(df, 'Description of Property', by_count=True)
    if save_plots:
        fig.savefig(f"{output_dir}/proportions_property_type_count.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print("\n--- Property Type Proportions (by value) ---")
    fig = plot_category_proportions(df, 'Description of Property', by_count=False)
    if save_plots:
        fig.savefig(f"{output_dir}/proportions_property_type_value.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Fractions over time by property type (counts & value)
    print("\n--- Property Type Fractions Over Time (Count) ---")
    fig = plot_category_fraction_over_time(
        df,
        'Description of Property',
        by_value=False,
        categories=property_types
    )
    if save_plots:
        fig.savefig(f"{output_dir}/fractions_property_type_count.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    print("\n--- Property Type Fractions Over Time (Value) ---")
    fig = plot_category_fraction_over_time(
        df,
        'Description of Property',
        by_value=True,
        categories=property_types
    )
    if save_plots:
        fig.savefig(f"{output_dir}/fractions_property_type_value.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Fractions over time by VAT Exclusive
    print("\n--- VAT Exclusive Fractions Over Time (Count) ---")
    fig = plot_category_fraction_over_time(
        df,
        'VAT Exclusive',
        by_value=False
    )
    if save_plots:
        fig.savefig(f"{output_dir}/fractions_vat_count.png", dpi=150, bbox_inches='tight')
    plt.close(fig)

    print("\n--- VAT Exclusive Fractions Over Time (Value) ---")
    fig = plot_category_fraction_over_time(
        df,
        'VAT Exclusive',
        by_value=True
    )
    if save_plots:
        fig.savefig(f"{output_dir}/fractions_vat_value.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Price distribution by property type
    print("\n--- Price Distribution by Property Type ---")
    fig = plot_price_distribution_by_category(df, 'Description of Property')
    if save_plots:
        fig.savefig(f"{output_dir}/price_dist_by_property_type.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    # Price index for new vs second-hand
    print("\n--- Price Index: New Dwelling ---")
    fig = plot_price_index_by_category(df, 'Description of Property', 'New Dwelling house /Apartment')
    if save_plots:
        fig.savefig(f"{output_dir}/price_index_new.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print("\n--- Price Index: Second-Hand Dwelling ---")
    fig = plot_price_index_by_category(df, 'Description of Property', 'Second-Hand Dwelling house /Apartment')
    if save_plots:
        fig.savefig(f"{output_dir}/price_index_secondhand.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    # Load data
    df = load_ppr_data()
    
    # Run analysis
    run_category_analysis(df, save_plots=False)

