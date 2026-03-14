/**
 * Charts functionality for PPR Dashboard
 * Uses Plotly.js for interactive visualizations
 */

// Chart theme configuration
const chartTheme = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: {
        family: 'DM Sans, sans-serif',
        color: '#8b98a5'
    },
    colorway: ['#1d9bf0', '#22c55e', '#eab308', '#f97316', '#ef4444', '#8b5cf6', '#ec4899'],
    xaxis: {
        gridcolor: '#2f3640',
        linecolor: '#2f3640',
        tickcolor: '#2f3640',
        zerolinecolor: '#2f3640'
    },
    yaxis: {
        gridcolor: '#2f3640',
        linecolor: '#2f3640',
        tickcolor: '#2f3640',
        zerolinecolor: '#2f3640'
    }
};

const chartConfig = {
    responsive: true,
    displayModeBar: true,
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    displaylogo: false
};

// Format large numbers
function formatNumber(num) {
    if (num >= 1e9) return (num / 1e9).toFixed(1) + 'B';
    if (num >= 1e6) return (num / 1e6).toFixed(1) + 'M';
    if (num >= 1e3) return (num / 1e3).toFixed(1) + 'K';
    return num.toLocaleString();
}

// Load all charts
async function loadCharts() {
    const filters = getFilterValues();
    
    await Promise.all([
        loadTimeSeriesChart(filters),
        loadPriceTrendsChart(filters),
        loadCountyChart(filters),
        loadSeasonalityChart()
    ]);
}

// Time Series Chart - Sales Count
async function loadTimeSeriesChart(filters) {
    const params = new URLSearchParams();
    if (filters.counties) params.append('counties', filters.counties);
    if (filters.property_types) params.append('property_types', filters.property_types);
    
    try {
        const response = await fetch(`/api/stats/time-series?${params.toString()}`);
        const result = await response.json();
        const data = result.data;
        
        if (!data || data.length === 0) {
            document.getElementById('chart-time-series').innerHTML = 
                '<p style="color: var(--text-muted); text-align: center; padding: 40px;">No data available</p>';
            return;
        }
        
        const trace = {
            x: data.map(d => d.month),
            y: data.map(d => d.count),
            type: 'scatter',
            mode: 'lines',
            fill: 'tozeroy',
            fillcolor: 'rgba(29, 155, 240, 0.1)',
            line: {
                color: '#1d9bf0',
                width: 2
            },
            hovertemplate: '%{x}<br>Sales: %{y:,}<extra></extra>'
        };
        
        const layout = {
            ...chartTheme,
            margin: { t: 20, r: 20, b: 60, l: 60 },
            xaxis: {
                ...chartTheme.xaxis,
                title: '',
                tickangle: -45,
                nticks: 12
            },
            yaxis: {
                ...chartTheme.yaxis,
                title: 'Number of Sales'
            },
            hovermode: 'x unified'
        };
        
        Plotly.newPlot('chart-time-series', [trace], layout, chartConfig);
        
    } catch (error) {
        console.error('Failed to load time series chart:', error);
    }
}

// Price Trends Chart - Mean/Median
async function loadPriceTrendsChart(filters) {
    const params = new URLSearchParams();
    if (filters.counties) params.append('counties', filters.counties);
    if (filters.property_types) params.append('property_types', filters.property_types);
    
    try {
        const response = await fetch(`/api/stats/time-series?${params.toString()}`);
        const result = await response.json();
        const data = result.data;
        
        if (!data || data.length === 0) {
            document.getElementById('chart-price-trends').innerHTML = 
                '<p style="color: var(--text-muted); text-align: center; padding: 40px;">No data available</p>';
            return;
        }
        
        const traceMean = {
            x: data.map(d => d.month),
            y: data.map(d => d.mean_price),
            type: 'scatter',
            mode: 'lines',
            name: 'Mean',
            line: {
                color: '#ef4444',
                width: 2
            },
            hovertemplate: 'Mean: €%{y:,.0f}<extra></extra>'
        };
        
        const traceMedian = {
            x: data.map(d => d.month),
            y: data.map(d => d.median_price),
            type: 'scatter',
            mode: 'lines',
            name: 'Median',
            line: {
                color: '#22c55e',
                width: 2,
                dash: 'dash'
            },
            hovertemplate: 'Median: €%{y:,.0f}<extra></extra>'
        };
        
        const layout = {
            ...chartTheme,
            margin: { t: 20, r: 20, b: 60, l: 80 },
            xaxis: {
                ...chartTheme.xaxis,
                title: '',
                tickangle: -45,
                nticks: 12
            },
            yaxis: {
                ...chartTheme.yaxis,
                title: 'Price (€)',
                tickformat: ',.0f',
                tickprefix: '€'
            },
            legend: {
                orientation: 'h',
                yanchor: 'bottom',
                y: 1.02,
                xanchor: 'right',
                x: 1,
                font: { color: '#8b98a5' }
            },
            hovermode: 'x unified'
        };
        
        Plotly.newPlot('chart-price-trends', [traceMean, traceMedian], layout, chartConfig);
        
    } catch (error) {
        console.error('Failed to load price trends chart:', error);
    }
}

// County Bar Chart
async function loadCountyChart(filters) {
    const params = new URLSearchParams();
    if (filters.year) params.append('year', filters.year);
    
    try {
        const response = await fetch(`/api/stats/by-county?${params.toString()}`);
        const result = await response.json();
        let data = result.data;
        
        if (!data || data.length === 0) {
            document.getElementById('chart-by-county').innerHTML = 
                '<p style="color: var(--text-muted); text-align: center; padding: 40px;">No data available</p>';
            return;
        }
        
        // Sort by mean price descending
        data = data.sort((a, b) => b.mean_price - a.mean_price);
        
        // Color based on price
        const maxPrice = Math.max(...data.map(d => d.mean_price));
        const colors = data.map(d => {
            const ratio = d.mean_price / maxPrice;
            if (ratio > 0.8) return '#ef4444';
            if (ratio > 0.6) return '#f97316';
            if (ratio > 0.4) return '#eab308';
            return '#22c55e';
        });
        
        const trace = {
            x: data.map(d => d.county),
            y: data.map(d => d.mean_price),
            type: 'bar',
            marker: {
                color: colors,
                line: {
                    color: '#1a1f26',
                    width: 1
                }
            },
            hovertemplate: '%{x}<br>Mean: €%{y:,.0f}<extra></extra>'
        };
        
        const layout = {
            ...chartTheme,
            margin: { t: 20, r: 20, b: 100, l: 80 },
            xaxis: {
                ...chartTheme.xaxis,
                title: '',
                tickangle: -45
            },
            yaxis: {
                ...chartTheme.yaxis,
                title: 'Mean Price (€)',
                tickformat: ',.0f',
                tickprefix: '€'
            }
        };
        
        Plotly.newPlot('chart-by-county', [trace], layout, chartConfig);
        
    } catch (error) {
        console.error('Failed to load county chart:', error);
    }
}

// Seasonality Chart
async function loadSeasonalityChart() {
    try {
        const response = await fetch('/api/stats/seasonality');
        const result = await response.json();
        const data = result.data;
        
        if (!data || data.length === 0) {
            document.getElementById('chart-seasonality').innerHTML = 
                '<p style="color: var(--text-muted); text-align: center; padding: 40px;">No data available</p>';
            return;
        }
        
        const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
        
        const trace = {
            x: data.map(d => monthNames[d.month - 1]),
            y: data.map(d => d.avg_count),
            type: 'bar',
            marker: {
                color: data.map((d, i) => {
                    const hue = (i / 12) * 360;
                    return `hsl(${hue}, 70%, 50%)`;
                }),
                line: {
                    color: '#1a1f26',
                    width: 1
                }
            },
            hovertemplate: '%{x}<br>Avg Sales: %{y:,.0f}<extra></extra>'
        };
        
        const layout = {
            ...chartTheme,
            margin: { t: 20, r: 20, b: 40, l: 60 },
            xaxis: {
                ...chartTheme.xaxis,
                title: ''
            },
            yaxis: {
                ...chartTheme.yaxis,
                title: 'Avg Monthly Sales'
            }
        };
        
        Plotly.newPlot('chart-seasonality', [trace], layout, chartConfig);
        
    } catch (error) {
        console.error('Failed to load seasonality chart:', error);
    }
}

// Export function
window.loadCharts = loadCharts;

