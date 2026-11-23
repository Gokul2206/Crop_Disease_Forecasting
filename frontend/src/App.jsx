import React, { useEffect, useRef, useState } from 'react';
import mapboxgl from 'mapbox-gl';
import { MapboxOverlay } from '@deck.gl/mapbox';
import { GridLayer } from '@deck.gl/aggregation-layers';
import 'mapbox-gl/dist/mapbox-gl.css';

import mockData from './mock_disease_data.json';
import farmBounds from './farm_bounds.json';

const FREE_SATELLITE_STYLE = {
  version: 8,
  sources: {
    'esri-satellite': {
      type: 'raster',
      tiles: [
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
      ],
      tileSize: 256,
      maxzoom: 15
    },
    'geotiff-footprint': {
      type: 'geojson',
      data: farmBounds.footprint
    }
  },
  layers: [
    {
      id: 'satellite-layer',
      type: 'raster',
      source: 'esri-satellite'
    },
    {
      id: 'geotiff-boundary-fill',
      type: 'fill',
      source: 'geotiff-footprint',
      paint: {
        'fill-color': '#00e5ff',
        'fill-opacity': 0.06
      }
    },
    {
      id: 'geotiff-boundary-line',
      type: 'line',
      source: 'geotiff-footprint',
      paint: {
        'line-color': '#00e5ff',
        'line-width': 2.5
      }
    }
  ]
};

const MAX_STRESS = Math.max(...mockData.map(d => d.stress_level || 0), 1);

function getSeverityMeta(score) {
  const ratio = score / MAX_STRESS;
  if (ratio >= 0.67) return { label: 'Severe Fungal Blight', color: '#ff4d4d' };
  if (ratio >= 0.34) return { label: 'Moderate Crop Stress', color: '#ffd200' };
  return { label: 'Healthy Canopy', color: '#00dc64' };
}

export default function App() {
  const mapContainer = useRef(null);
  const mapRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);

  useEffect(() => {
    if (mapRef.current) return;

    const map = new mapboxgl.Map({
      container: mapContainer.current,
      style: FREE_SATELLITE_STYLE,
      accessToken: import.meta.env.VITE_MAPBOX_TOKEN,
      center: farmBounds.center,
      zoom: 13.3,
      pitch: 52,
      bearing: 15,
      antialias: true
    });

    const overlay = new MapboxOverlay({
      interleaved: false,
      layers: [
        new GridLayer({
          id: 'disease-heatmap',
          data: mockData,
          pickable: true,
          extruded: true,
          cellSize: 260,
          coverage: 0.85,
          elevationRange: [30, 260],
          elevationScale: 1,
          elevationAggregation: 'MEAN',
          colorAggregation: 'MEAN',
          getPosition: d => [d.lng, d.lat],
          getElevationWeight: d => d.stress_level,
          getColorWeight: d => d.stress_level,
          colorRange: [
            [0, 220, 100, 170],
            [255, 210, 0, 210],
            [255, 45, 45, 240]
          ],
          onHover: info => {
            if (info.object) {
              setHoverInfo({
                x: info.x,
                y: info.y,
                object: info.object
              });
            } else {
              setHoverInfo(null);
            }
          }
        })
      ]
    });

    map.addControl(overlay);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  const hoveredScore = hoverInfo
    ? hoverInfo.object.colorValue ?? hoverInfo.object.elevationValue ?? 0
    : 0;
  const hoveredMeta = hoverInfo ? getSeverityMeta(hoveredScore) : null;
  const hoveredCoords = hoverInfo?.object?.position || [0, 0];

  return (
    <div style={{ width: '100vw', height: '100vh', position: 'relative', overflow: 'hidden' }}>
      <div ref={mapContainer} style={{ width: '100%', height: '100%' }} />

      {/* Top-Left Anomaly Alert & Verified GIS Metadata Panel */}
      <div style={uiStyle}>
        <h2 style={{ margin: '0 0 8px 0', color: '#ff4d4d' }}>🚨 TerraSpectra Anomaly Detected</h2>
        <p style={{ margin: '0 0 8px 0', fontSize: '14px', color: '#ccc' }}>
          Zone 4 shows severe chlorophyll degradation.<br />
          <strong>Predicted: Fungal Blight (3 Weeks Out)</strong>
        </p>
        <div style={{ fontSize: '11px', color: '#00e5ff', borderTop: '1px solid #333', paddingTop: '6px' }}>
          GIS Verified: {farmBounds.bounds.south}°N–{farmBounds.bounds.north}°N, {farmBounds.bounds.west}°E–{farmBounds.bounds.east}°E
        </div>
      </div>

      {/* Bottom-Right Severity Legend */}
      <div style={legendStyle}>
        <div style={{ fontWeight: 600, marginBottom: '8px', fontSize: '13px', color: '#eee' }}>
          Crop Stress Severity
        </div>
        <div style={legendRowStyle}>
          <span style={{ ...swatchStyle, background: '#00dc64' }} /> Healthy Canopy
        </div>
        <div style={legendRowStyle}>
          <span style={{ ...swatchStyle, background: '#ffd200' }} /> Moderate Stress
        </div>
        <div style={legendRowStyle}>
          <span style={{ ...swatchStyle, background: '#ff4d4d' }} /> Severe Fungal Blight
        </div>
        <div style={{ ...legendRowStyle, marginTop: '8px', paddingTop: '6px', borderTop: '1px solid #333' }}>
          <span style={{ ...swatchStyle, background: 'transparent', border: '2px solid #00e5ff' }} /> GeoTIFF GPS Bounds
        </div>
      </div>

      {/* Interactive Hover Tooltip */}
      {hoverInfo && hoveredMeta && (
        <div
          style={{
            ...tooltipStyle,
            left: hoverInfo.x + 14,
            top: hoverInfo.y + 14
          }}
        >
          <div style={{ fontWeight: 700, color: hoveredMeta.color, marginBottom: '4px' }}>
            {hoveredMeta.label}
          </div>
          <div>Mean Stress Score: <strong>{Number(hoveredScore).toFixed(2)}</strong></div>
          <div>Grid Samples: <strong>{hoverInfo.object.count ?? 1}</strong></div>
          <div style={{ color: '#aaa', fontSize: '11px', marginTop: '4px' }}>
            GPS: {hoveredCoords[1].toFixed(4)}, {hoveredCoords[0].toFixed(4)}
          </div>
        </div>
      )}
    </div>
  );
}

const uiStyle = {
  position: 'absolute',
  top: 20,
  left: 20,
  zIndex: 1,
  background: 'rgba(20, 20, 20, 0.9)',
  color: 'white',
  padding: '18px 20px',
  borderRadius: '8px',
  fontFamily: 'system-ui, sans-serif',
  border: '1px solid #444',
  boxShadow: '0 4px 15px rgba(0,0,0,0.5)'
};

const legendStyle = {
  position: 'absolute',
  bottom: 24,
  right: 20,
  zIndex: 1,
  background: 'rgba(20, 20, 20, 0.9)',
  color: '#ddd',
  padding: '12px 16px',
  borderRadius: '8px',
  fontFamily: 'system-ui, sans-serif',
  fontSize: '12px',
  border: '1px solid #444',
  boxShadow: '0 4px 12px rgba(0,0,0,0.45)'
};

const legendRowStyle = {
  display: 'flex',
  alignItems: 'center',
  gap: '8px',
  marginTop: '5px'
};

const swatchStyle = {
  width: '12px',
  height: '12px',
  borderRadius: '3px',
  display: 'inline-block',
  boxSizing: 'border-box'
};

const tooltipStyle = {
  position: 'absolute',
  zIndex: 2,
  pointerEvents: 'none',
  background: 'rgba(15, 15, 15, 0.94)',
  color: '#fff',
  padding: '10px 12px',
  borderRadius: '6px',
  fontSize: '12px',
  fontFamily: 'system-ui, sans-serif',
  border: '1px solid #555',
  boxShadow: '0 4px 14px rgba(0,0,0,0.6)',
  minWidth: '175px'
};