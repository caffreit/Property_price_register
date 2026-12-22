/**
 * Map functionality for PPR Dashboard
 * Uses Leaflet with MarkerCluster plugin
 */

// Global map reference
window.pprMap = null;
let markerClusterGroup = null;

// Price color scale
function getPriceColor(price) {
    if (price < 200000) return '#22c55e';      // Green
    if (price < 400000) return '#eab308';      // Yellow
    if (price < 700000) return '#f97316';      // Orange
    if (price < 1000000) return '#ef4444';     // Red
    return '#7c3aed';                           // Purple
}

// Format currency
function formatPrice(price) {
    return '€' + price.toLocaleString('en-IE', {
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    });
}

// Format date
function formatDate(dateStr) {
    const date = new Date(dateStr);
    return date.toLocaleDateString('en-IE', {
        day: 'numeric',
        month: 'short',
        year: 'numeric'
    });
}

// Create popup content
function createPopupContent(marker) {
    return `
        <div class="property-popup">
            <div class="popup-price">${formatPrice(marker.price)}</div>
            <div class="popup-address">${marker.address}</div>
            <div class="popup-details">
                <span><strong>County:</strong> ${marker.county}</span>
                <span><strong>Date:</strong> ${formatDate(marker.date)}</span>
                <span><strong>Type:</strong> ${marker.property_type || 'N/A'}</span>
                ${marker.eircode ? `<span><strong>Eircode:</strong> ${marker.eircode}</span>` : ''}
                ${marker.size ? `<span><strong>Size:</strong> ${marker.size}</span>` : ''}
                ${marker.source ? `<span><strong>Geo:</strong> ${marker.source}${marker.matched_label ? ' (' + marker.matched_label + ')' : ''}</span>` : ''}
            </div>
        </div>
    `;
}

// Create circle marker with price-based color
function createMarker(data) {
    const marker = L.circleMarker([data.lat, data.lng], {
        radius: 6,
        fillColor: getPriceColor(data.price),
        color: '#1a1f26',
        weight: 1,
        opacity: 1,
        fillOpacity: 0.8
    });
    
    marker.bindPopup(createPopupContent(data), {
        maxWidth: 300,
        className: 'custom-popup'
    });
    
    return marker;
}

// Initialize map
async function initializeMap() {
    // Create map centered on Ireland
    window.pprMap = L.map('map', {
        center: [53.5, -7.5],
        zoom: 7,
        minZoom: 6,
        maxZoom: 18
    });
    
    // Add dark tile layer (Esri Dark Gray Canvas - no API key required)
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
        attribution: '&copy; Esri',
        maxZoom: 16
    }).addTo(window.pprMap);
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {
        maxZoom: 16,
        opacity: 0.85
    }).addTo(window.pprMap);
    
    // Create marker cluster group
    markerClusterGroup = L.markerClusterGroup({
        chunkedLoading: true,
        chunkInterval: 100,
        chunkDelay: 50,
        maxClusterRadius: 50,
        spiderfyOnMaxZoom: true,
        showCoverageOnHover: false,
        zoomToBoundsOnClick: true,
        disableClusteringAtZoom: 16,
        iconCreateFunction: function(cluster) {
            const count = cluster.getChildCount();
            let size = 'small';
            let dimension = 30;
            
            if (count >= 100) {
                size = 'large';
                dimension = 50;
            } else if (count >= 10) {
                size = 'medium';
                dimension = 40;
            }
            
            return L.divIcon({
                html: `<div><span>${count >= 1000 ? Math.round(count/1000) + 'k' : count}</span></div>`,
                className: `marker-cluster marker-cluster-${size}`,
                iconSize: L.point(dimension, dimension)
            });
        }
    });
    
    window.pprMap.addLayer(markerClusterGroup);
    
    // Load initial markers
    await refreshMap();
}

// Refresh map with current filters
async function refreshMap() {
    const filters = getFilterValues();
    
    // Build query string
    const params = new URLSearchParams();
    if (filters.counties) params.append('counties', filters.counties);
    if (filters.price_min) params.append('price_min', filters.price_min);
    if (filters.price_max) params.append('price_max', filters.price_max);
    if (filters.property_types) params.append('property_types', filters.property_types);
    
    try {
        const response = await fetch(`/api/markers?${params.toString()}`);
        const data = await response.json();
        
        // Clear existing markers
        markerClusterGroup.clearLayers();
        
        // Add new markers
        const markers = data.markers.map(m => createMarker(m));
        markerClusterGroup.addLayers(markers);
        
        // Update stats
        document.getElementById('stat-markers').textContent = 
            data.count.toLocaleString() + (data.truncated ? '+' : '');
        
        // Fit bounds if we have markers
        if (markers.length > 0) {
            const bounds = markerClusterGroup.getBounds();
            if (bounds.isValid()) {
                window.pprMap.fitBounds(bounds, { padding: [50, 50] });
            }
        }
        
        console.log(`Loaded ${data.count} markers`);
        
    } catch (error) {
        console.error('Failed to load markers:', error);
    }
}

// Export functions
window.initializeMap = initializeMap;
window.refreshMap = refreshMap;

