import React, { useEffect, useMemo, useRef, useState } from 'react';
import mapboxgl from 'mapbox-gl';
import { MapboxOverlay } from '@deck.gl/mapbox';
import { GridLayer } from '@deck.gl/aggregation-layers';
import 'mapbox-gl/dist/mapbox-gl.css';
import './App.css';

import mockData from './mock_disease_data.json';
import farmBounds from './farm_bounds.json';
import analyticsSummary from './analytics_summary.json';
import NavRail from './components/NavRail';
import TopBar from './components/TopBar';
import KpiStrip from './components/KpiStrip';
import SpectralCard from './components/SpectralCard';
import ZoneRiskCard from './components/ZoneRiskCard';
import {
  TOTAL_ACRES,
  getSeverityMeta,
  findNearestPatch,
  exportSeverePrescriptionCSV
} from './utils/severity';

const ACRES_PER_PATCH = TOTAL_ACRES / (mockData.length || 1);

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
        'fill-color': '#22d3ee',
        'fill-opacity': 0.06
      }
    },
    {
      id: 'geotiff-boundary-line',
      type: 'line',
      source: 'geotiff-footprint',
      paint: {
        'line-color': '#22d3ee',
        'line-width': 2.5
      }
    }
  ]
};

const FULL_RIGHT_NAVS = ['layers', 'spectral', 'training', 'alerts'];

export default function App() {
  const mapContainer = useRef(null);
  const mapRef = useRef(null);
  const overlayRef = useRef(null);

  const [activeNav, setActiveNav] = useState('dashboard');
  const [severityFilter, setSeverityFilter] = useState('ALL');
  const [is3D, setIs3D] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showBounds, setShowBounds] = useState(true);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [activePatch, setActivePatch] = useState(
    () => mockData.find(d => d.stress_level >= 8) || mockData[0]
  );

  const stats = useMemo(() => {
    const healthy = mockData.filter(d => d.stress_level < 4).length;
    const moderate = mockData.filter(d => d.stress_level >= 4 && d.stress_level < 8).length;
    const severe = mockData.filter(d => d.stress_level >= 8).length;
    const total = mockData.length || 1;
    return {
      total,
      healthy,
      moderate,
      severe,
      healthyPct: ((healthy / total) * 100).toFixed(1),
      moderatePct: ((moderate / total) * 100).toFixed(1),
      severePct: ((severe / total) * 100).toFixed(1),
      healthyAcres: Math.round(healthy * ACRES_PER_PATCH),
      moderateAcres: Math.round(moderate * ACRES_PER_PATCH),
      severeAcres: Math.round(severe * ACRES_PER_PATCH)
    };
  }, []);

  const filteredData = useMemo(() => {
    if (severityFilter === 'ALL') return mockData;
    return mockData.filter(d => getSeverityMeta(d.stress_level).key === severityFilter);
  }, [severityFilter]);

  useEffect(() => {
    if (mapRef.current) return;

    const map = new mapboxgl.Map({
      container: mapContainer.current,
      style: FREE_SATELLITE_STYLE,
      accessToken: import.meta.env.VITE_MAPBOX_TOKEN,
      center: farmBounds.center,
      zoom: 13.1,
      pitch: 52,
      bearing: 15,
      antialias: true
    });

    const overlay = new MapboxOverlay({
      interleaved: false,
      layers: []
    });

    map.addControl(overlay);
    mapRef.current = map;
    overlayRef.current = overlay;

    const resizeObserver = new ResizeObserver(() => {
      map.resize();
    });
    resizeObserver.observe(mapContainer.current);

    return () => {
      resizeObserver.disconnect();
      map.remove();
      mapRef.current = null;
      overlayRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!overlayRef.current) return;

    const layers = showHeatmap
      ? [
          new GridLayer({
            id: 'disease-heatmap',
            data: filteredData,
            pickable: true,
            extruded: is3D,
            cellSize: 260,
            coverage: 0.85,
            elevationRange: [30, 250],
            elevationScale: 1,
            elevationAggregation: 'MEAN',
            colorAggregation: 'MEAN',
            colorDomain: [1, 10],
            getPosition: d => [d.lng, d.lat],
            getElevationWeight: d => d.stress_level,
            getColorWeight: d => d.stress_level,
            colorRange: [
              [34, 197, 94, 185],
              [245, 183, 47, 220],
              [239, 68, 68, 245]
            ],
            onHover: info => {
              if (info.object) {
                setHoverInfo({ x: info.x, y: info.y, object: info.object });
              } else {
                setHoverInfo(null);
              }
            },
            onClick: info => {
              if (info.object?.position) {
                const [lng, lat] = info.object.position;
                setActivePatch(findNearestPatch(mockData, lng, lat));
              }
            }
          })
        ]
      : [];

    overlayRef.current.setProps({ layers });
  }, [filteredData, showHeatmap, is3D]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const applyVisibility = () => {
      const vis = showBounds ? 'visible' : 'none';
      if (map.getLayer('geotiff-boundary-fill')) {
        map.setLayoutProperty('geotiff-boundary-fill', 'visibility', vis);
      }
      if (map.getLayer('geotiff-boundary-line')) {
        map.setLayoutProperty('geotiff-boundary-line', 'visibility', vis);
      }
    };

    if (map.isStyleLoaded()) {
      applyVisibility();
    } else {
      map.once('load', applyVisibility);
    }
  }, [showBounds]);

  useEffect(() => {
    mapRef.current?.easeTo({
      pitch: is3D ? 52 : 0,
      bearing: is3D ? 15 : 0,
      duration: 450
    });
  }, [is3D]);

  const handleResetCamera = () => {
    mapRef.current?.flyTo({
      center: farmBounds.center,
      zoom: 13.1,
      pitch: is3D ? 52 : 0,
      bearing: is3D ? 15 : 0,
      duration: 600
    });
  };

  const focusSevereCore = () => {
    setSeverityFilter('SEVERE');
    const sample = mockData.find(d => getSeverityMeta(d.stress_level).key === 'SEVERE');
    if (sample) {
      setActivePatch(sample);
      mapRef.current?.flyTo({
        center: [sample.lng, sample.lat],
        zoom: 13.6,
        pitch: is3D ? 52 : 0,
        duration: 600
      });
    }
  };

  const handleNavChange = navId => {
    if (navId === 'reset') {
      setActiveNav('dashboard');
      setSeverityFilter('ALL');
      setShowHeatmap(true);
      setShowBounds(true);
      handleResetCamera();
      return;
    }

    setActiveNav(navId);

    if (navId === 'dashboard') {
      setSeverityFilter('ALL');
      handleResetCamera();
    } else if (navId === 'layers') {
      setShowBounds(prev => !prev);
    } else if (navId === 'alerts') {
      focusSevereCore();
    }
  };

  const fullRightMode = FULL_RIGHT_NAVS.includes(activeNav);
  const hoveredScore = hoverInfo
    ? hoverInfo.object.colorValue ?? hoverInfo.object.elevationValue ?? 0
    : 0;
  const hoveredMeta = hoverInfo ? getSeverityMeta(hoveredScore) : null;
  const hoveredCoords = hoverInfo?.object?.position || [0, 0];

  return (
    <div className="bento-app">
      <NavRail
        activeNav={activeNav}
        onNavChange={handleNavChange}
        severeCount={stats.severe}
      />

      <div className="bento-main-col">
        <TopBar
          totalAcres={TOTAL_ACRES}
          crs={farmBounds.crs}
          onExportPrescription={() => exportSeverePrescriptionCSV(mockData)}
          onResetCamera={handleResetCamera}
        />

        <div className="bento-content">
          <KpiStrip
            stats={stats}
            totalAcres={TOTAL_ACRES}
            severityFilter={severityFilter}
            onFilterChange={setSeverityFilter}
          />

          <div className="bento-workspace">
            <section className="bento-card">
              <div className="bento-card-header">
                <h2 className="bento-card-title">3D Hyperspectral Risk Map</h2>
                <div className="bento-map-toolbar">
                  <button
                    type="button"
                    onClick={() => setIs3D(prev => !prev)}
                    className={`bento-tool-pill ${is3D ? 'bento-tool-pill--active' : ''}`}
                  >
                    {is3D ? '3D View' : '2D View'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowHeatmap(prev => !prev)}
                    className={`bento-tool-pill ${showHeatmap ? 'bento-tool-pill--active' : ''}`}
                  >
                    Heatmap
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowBounds(prev => !prev)}
                    className={`bento-tool-pill ${showBounds ? 'bento-tool-pill--active' : ''}`}
                  >
                    GPS Bounds
                  </button>
                </div>
              </div>

              <div className="bento-map-body">
                <div ref={mapContainer} className="bento-map-canvas" />

                <div className="bento-map-zoom">
                  <button
                    type="button"
                    onClick={() => mapRef.current?.zoomIn({ duration: 250 })}
                    className="bento-zoom-btn"
                    title="Zoom in"
                  >
                    +
                  </button>
                  <button
                    type="button"
                    onClick={() => mapRef.current?.zoomOut({ duration: 250 })}
                    className="bento-zoom-btn"
                    title="Zoom out"
                  >
                    −
                  </button>
                  <button
                    type="button"
                    onClick={handleResetCamera}
                    className="bento-zoom-btn"
                    title="Reset north & center"
                  >
                    ▲
                  </button>
                </div>

                <div className="bento-map-footer-bar">
                  <span className="bento-map-leg">
                    <span className="bento-swatch bento-swatch--green" /> Healthy
                  </span>
                  <span className="bento-map-leg">
                    <span className="bento-swatch bento-swatch--yellow" /> Moderate
                  </span>
                  <span className="bento-map-leg">
                    <span className="bento-swatch bento-swatch--red" /> Severe
                  </span>
                  <span className="bento-map-leg">
                    <span className="bento-swatch bento-swatch--bounds" /> GeoTIFF
                  </span>
                </div>

                {hoverInfo && hoveredMeta && (
                  <div
                    className="bento-tooltip"
                    style={{ left: hoverInfo.x + 14, top: hoverInfo.y + 14 }}
                  >
                    <div className="bento-tooltip-title" style={{ color: hoveredMeta.color }}>
                      {hoveredMeta.zoneName} · {hoveredMeta.shortLabel}
                    </div>
                    <div>Stress Score: <strong>{Number(hoveredScore).toFixed(1)} / 10</strong></div>
                    <div className="bento-tooltip-sub">
                      {hoveredCoords[1].toFixed(4)}°N, {hoveredCoords[0].toFixed(4)}°E
                    </div>
                  </div>
                )}
              </div>
            </section>

            <div className="bento-right-col">
              {!fullRightMode && <SpectralCard activePatch={activePatch} />}
              <ZoneRiskCard
                activePatch={activePatch}
                activeNav={activeNav}
                analyticsSummary={analyticsSummary}
                fullRightMode={fullRightMode}
                onBackToDashboard={() => handleNavChange('dashboard')}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}