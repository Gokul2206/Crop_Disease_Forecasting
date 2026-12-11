import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import mapboxgl from 'mapbox-gl';
import { MapboxOverlay } from '@deck.gl/mapbox';
import { GridLayer } from '@deck.gl/aggregation-layers';
import 'mapbox-gl/dist/mapbox-gl.css';
import './App.css';

import week3Analytics from './week3_analytics.json';
import fallbackBounds from './farm_bounds.json';
import NavRail from './components/NavRail';
import TopBar from './components/TopBar';
import KpiStrip from './components/KpiStrip';
import SpectralCard from './components/SpectralCard';
import AnalyticsCard from './components/AnalyticsCard';
import RightDetailPanel from './components/RightDetailPanel';
import TimelineBar from './components/TimelineBar';
import {
  TOTAL_ACRES,
  getSeverityMeta,
  findNearestPatch,
  exportSeverePrescriptionCSV
} from './utils/severity';
import {
  runTiledInference,
  fetchPatchSpectrum,
  fetchPatchAttention,
  fetchHistoricalTimeline,
  getStitchedMapUrl
} from './utils/api';

const FALLBACK_PATCHES = week3Analytics.patches;
const FULL_RIGHT_NAVS = ['layers', 'spectral', 'training', 'alerts'];

function buildFallbackTimeline(basePatches) {
  const severePts = basePatches.filter(p => p.stress_level >= 7.5);
  const refPts = severePts.length > 0 ? severePts : basePatches;
  const cx = refPts.reduce((acc, p) => acc + p.lng, 0) / Math.max(refPts.length, 1);
  const cy = refPts.reduce((acc, p) => acc + p.lat, 0) / Math.max(refPts.length, 1);

  const dists = basePatches.map(p => Math.hypot(p.lng - cx, p.lat - cy));
  const maxDist = Math.max(...dists, 1e-6);
  const acresPerPatch = TOTAL_ACRES / Math.max(basePatches.length, 1);

  const stages = [
    {
      id: 't-4',
      label: 'T-4 Wks',
      title: 'Baseline Canopy Scan',
      stage: 'historical',
      scale: 0.22,
      description: 'Uniform chlorophyll vigor across Sector 4; minor moisture dip in central cells.'
    },
    {
      id: 't-2',
      label: 'T-2 Wks',
      title: 'Incipient Stress Onset',
      stage: 'historical',
      scale: 0.52,
      description: 'Early red-edge inflection shift emerges in Zone 4A core; invisible in RGB.'
    },
    {
      id: 't-1',
      label: 'T-1 Wk',
      title: 'Pre-Symptomatic Spread',
      stage: 'historical',
      scale: 0.78,
      description: 'NIR cellular reflectance drops across central core as buffer halo expands.'
    },
    {
      id: 't0',
      label: 'Current Scan',
      title: 'Live 3D-CNN + ViT Inference',
      stage: 'current',
      scale: 1.0,
      description: 'Active satellite pass flags pre-symptomatic fungal blight 3 weeks early.'
    },
    {
      id: 't+3',
      label: '+3 Wk Forecast',
      title: 'Unmitigated Outbreak Projection',
      stage: 'forecast',
      scale: 1.38,
      description: 'Projected blight expansion into Zone 4B buffer without preventative spray.'
    }
  ];

  return stages.map(st => {
    const preds = basePatches.map((p, idx) => {
      const baseStress = Number(p.stress_level ?? 1);
      const proximity = 1 - dists[idx] / maxDist;
      let stress = baseStress;

      if (st.stage === 'historical') {
        stress = Math.min(10, Math.max(1, 1 + (baseStress - 1) * st.scale * (0.65 + 0.5 * proximity)));
      } else if (st.stage === 'forecast') {
        const boost = 3.6 * Math.pow(proximity, 1.35);
        stress = Math.min(10, Math.max(1, baseStress * 1.15 + boost));
      }

      const clsInt = stress >= 7.5 ? 2 : stress >= 3.8 ? 1 : 0;
      const ratio = Math.min(1.2, Math.max(0, (stress - 1) / Math.max(baseStress - 1, 2.5)));
      const refCurve = p.healthy_reference;
      const patchCurve =
        Array.isArray(p.patch_reflectance) && Array.isArray(refCurve)
          ? st.stage === 'current'
            ? p.patch_reflectance
            : refCurve.map((rv, i) => Number((rv + (p.patch_reflectance[i] - rv) * ratio).toFixed(4)))
          : p.patch_reflectance;

      const baseNdvi = Number(p.ndvi ?? 0.72);
      const ndvi =
        st.stage === 'current'
          ? baseNdvi
          : Number(Math.min(0.88, Math.max(0.24, 0.85 - ((stress - 1) / 9) * 0.56)).toFixed(3));

      return {
        ...p,
        predicted_class: clsInt,
        stress_level: Number(stress.toFixed(2)),
        ndvi,
        patch_reflectance: patchCurve
      };
    });

    const moderate = preds.filter(x => x.stress_level >= 4 && x.stress_level < 8).length;
    const severe = preds.filter(x => x.stress_level >= 8).length;
    const avgNdvi = preds.reduce((acc, x) => acc + Number(x.ndvi ?? 0.6), 0) / Math.max(preds.length, 1);

    return {
      ...st,
      summary: {
        healthy: preds.length - moderate - severe,
        moderate,
        severe,
        at_risk_acres: Math.round((moderate + severe) * acresPerPatch),
        avg_ndvi: Number(avgNdvi.toFixed(3))
      },
      predictions: preds
    };
  });
}

function buildSatelliteStyle(footprint) {
  return {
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
        data: footprint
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
}

export default function App() {
  const mapContainer = useRef(null);
  const mapRef = useRef(null);
  const overlayRef = useRef(null);

  const [basePredictions, setBasePredictions] = useState(FALLBACK_PATCHES);
  const [timelineSnapshots, setTimelineSnapshots] = useState(() =>
    buildFallbackTimeline(FALLBACK_PATCHES)
  );
  const [timelineIndex, setTimelineIndex] = useState(3); // Default: Current Scan
  const [isPlayingTimeline, setIsPlayingTimeline] = useState(false);
  const [isTimelineLive, setIsTimelineLive] = useState(false);

  const [boundsData, setBoundsData] = useState(fallbackBounds);
  const [apiStatus, setApiStatus] = useState('offline');
  const [tilingMeta, setTilingMeta] = useState(null);
  const [isSyncing, setIsSyncing] = useState(false);
  const [statusToast, setStatusToast] = useState(null);

  const [activeNav, setActiveNav] = useState('dashboard');
  const [severityFilter, setSeverityFilter] = useState('ALL');
  const [is3D, setIs3D] = useState(true);
  const is3DRef = useRef(true);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showBounds, setShowBounds] = useState(true);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [selectedPatchId, setSelectedPatchId] = useState(
    () => (FALLBACK_PATCHES.find(d => d.stress_level >= 8) || FALLBACK_PATCHES[0]).patch_id
  );

  const [liveSpectrum, setLiveSpectrum] = useState(null);
  const [liveAttention, setLiveAttention] = useState(null);
  const [isLoadingPatch, setIsLoadingPatch] = useState(false);

  useEffect(() => {
    is3DRef.current = is3D;
  }, [is3D]);

  // Active snapshot & derived predictions for the currently selected week
  const activeSnapshot = timelineSnapshots[timelineIndex] || null;
  const isTimeTravel = activeSnapshot && activeSnapshot.stage !== 'current';

  const predictions = useMemo(() => {
    if (activeSnapshot?.predictions?.length) {
      return activeSnapshot.predictions;
    }
    return basePredictions;
  }, [activeSnapshot, basePredictions]);

  const activePatch = useMemo(() => {
    return (
      predictions.find(p => p.patch_id === selectedPatchId) ||
      predictions.find(p => p.stress_level >= 7.5) ||
      predictions[0]
    );
  }, [predictions, selectedPatchId]);

  const showToast = useCallback((message, tone = 'info') => {
    setStatusToast({ message, tone });
    window.setTimeout(() => {
      setStatusToast(prev => (prev?.message === message ? null : prev));
    }, 4500);
  }, []);

  const loadLiveTimeline = useCallback(async () => {
    try {
      const tl = await fetchHistoricalTimeline();
      if (Array.isArray(tl.snapshots) && tl.snapshots.length > 0) {
        setTimelineSnapshots(tl.snapshots);
        setTimelineIndex(tl.meta?.default_index ?? 3);
        setIsTimelineLive(true);
      }
    } catch {
      setIsTimelineLive(false);
    }
  }, []);

  const executeTiledScan = useCallback(
    async (file = null) => {
      setIsSyncing(true);
      setIsPlayingTimeline(false);
      try {
        const res = await runTiledInference({ file, stride: 16, batchSize: 16 });

        if (Array.isArray(res.predictions) && res.predictions.length > 0) {
          setBasePredictions(res.predictions);
          setTilingMeta(res.meta);
          setApiStatus('live');

          if (file) {
            // Build local progression anchored to the newly uploaded GeoTIFF
            setTimelineSnapshots(buildFallbackTimeline(res.predictions));
            setTimelineIndex(3);
            setIsTimelineLive(false);
          } else {
            await loadLiveTimeline();
          }
        }

        if (res.bounds?.footprint) {
          setBoundsData(res.bounds);
          const src = mapRef.current?.getSource('geotiff-footprint');
          if (src) src.setData(res.bounds.footprint);
          if (file && res.bounds.center) {
            mapRef.current?.flyTo({
              center: res.bounds.center,
              zoom: 13.1,
              pitch: is3DRef.current ? 52 : 0,
              duration: 700
            });
          }
        }

        if (file) {
          const pcaNote = res.meta?.pca_applied_live
            ? ` · Live PCA (${res.meta.pca_variance_pct}% var)`
            : '';
          showToast(
            `Stitched ${file.name}: ${res.meta.total_tiles_processed} tiles (${res.meta.peak_batch_ram_mb} MB peak RAM)${pcaNote}`,
            'success'
          );
        }
      } catch (err) {
        if (file) {
          showToast(err.message || 'GeoTIFF upload failed', 'error');
        } else {
          setApiStatus('offline');
        }
      } finally {
        setIsSyncing(false);
      }
    },
    [loadLiveTimeline, showToast]
  );

  // Sync live windowed tiled inference + timeline on startup
  useEffect(() => {
    executeTiledScan(null);
  }, [executeTiledScan]);

  // Play / Pause timeline animation loop
  useEffect(() => {
    if (!isPlayingTimeline || timelineSnapshots.length < 2) return;
    const timer = window.setInterval(() => {
      setTimelineIndex(prev => (prev + 1) % timelineSnapshots.length);
    }, 1450);
    return () => window.clearInterval(timer);
  }, [isPlayingTimeline, timelineSnapshots.length]);

  // Fetch live 200-band spectrum + ViT attention on Current Scan (historical/forecast use snapshot curves)
  useEffect(() => {
    if (!activePatch || apiStatus !== 'live' || isTimeTravel) {
      setLiveSpectrum(null);
      setLiveAttention(null);
      return;
    }

    let cancelled = false;
    setIsLoadingPatch(true);

    Promise.allSettled([
      fetchPatchSpectrum(activePatch.patch_id),
      fetchPatchAttention(activePatch.patch_id)
    ])
      .then(([specRes, attnRes]) => {
        if (cancelled) return;
        setLiveSpectrum(specRes.status === 'fulfilled' ? specRes.value : null);
        setLiveAttention(attnRes.status === 'fulfilled' ? attnRes.value : null);
      })
      .finally(() => {
        if (!cancelled) setIsLoadingPatch(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activePatch?.patch_id, apiStatus, isTimeTravel]);

  const stats = useMemo(() => {
    const healthy = predictions.filter(d => d.stress_level < 4).length;
    const moderate = predictions.filter(d => d.stress_level >= 4 && d.stress_level < 8).length;
    const severe = predictions.filter(d => d.stress_level >= 8).length;
    const total = predictions.length || 1;
    const acresPerPatch = TOTAL_ACRES / total;

    return {
      total,
      healthy,
      moderate,
      severe,
      healthyPct: ((healthy / total) * 100).toFixed(1),
      moderatePct: ((moderate / total) * 100).toFixed(1),
      severePct: ((severe / total) * 100).toFixed(1),
      healthyAcres: Math.round(healthy * acresPerPatch),
      moderateAcres: Math.round(moderate * acresPerPatch),
      severeAcres: Math.round(severe * acresPerPatch)
    };
  }, [predictions]);

  const filteredData = useMemo(() => {
    if (severityFilter === 'ALL') return predictions;
    return predictions.filter(d => getSeverityMeta(d.stress_level).key === severityFilter);
  }, [predictions, severityFilter]);

  useEffect(() => {
    if (mapRef.current) return;

    const map = new mapboxgl.Map({
      container: mapContainer.current,
      style: buildSatelliteStyle(fallbackBounds.footprint),
      accessToken: import.meta.env.VITE_MAPBOX_TOKEN,
      center: fallbackBounds.center,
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

    const resizeObserver = new ResizeObserver(() => map.resize());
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
            updateTriggers: {
              getElevationWeight: [timelineIndex, severityFilter],
              getColorWeight: [timelineIndex, severityFilter]
            },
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
                const nearest = findNearestPatch(predictions, lng, lat);
                if (nearest) setSelectedPatchId(nearest.patch_id);
              }
            }
          })
        ]
      : [];

    overlayRef.current.setProps({ layers });
  }, [filteredData, predictions, showHeatmap, is3D, timelineIndex, severityFilter]);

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
      center: boundsData.center,
      zoom: 13.1,
      pitch: is3D ? 52 : 0,
      bearing: is3D ? 15 : 0,
      duration: 600
    });
  };

  const handleDownloadStitched = () => {
    window.open(getStitchedMapUrl(), '_blank', 'noopener,noreferrer');
    showToast('Downloading stitched 3-band GeoTIFF (terraspectra_stitched_risk_map.tif)', 'info');
  };

  const handleSelectZone = zoneKey => {
    const nextFilter = severityFilter === zoneKey ? 'ALL' : zoneKey;
    setSeverityFilter(nextFilter);

    const sample = predictions.find(d => getSeverityMeta(d.stress_level).key === zoneKey);
    if (sample) {
      setSelectedPatchId(sample.patch_id);
      mapRef.current?.flyTo({
        center: [sample.lng, sample.lat],
        zoom: 13.6,
        pitch: is3D ? 52 : 0,
        duration: 600
      });
    }
  };

  const handleSelectTimeline = idx => {
    setIsPlayingTimeline(false);
    setTimelineIndex(idx);
  };

  const handleNavChange = navId => {
    if (navId === 'reset') {
      setActiveNav('dashboard');
      setSeverityFilter('ALL');
      setShowHeatmap(true);
      setShowBounds(true);
      setIsPlayingTimeline(false);
      setTimelineIndex(3);
      handleResetCamera();
      return;
    }

    const nextNav = activeNav === navId && navId !== 'dashboard' ? 'dashboard' : navId;
    setActiveNav(nextNav);

    if (nextNav === 'dashboard') {
      setSeverityFilter('ALL');
      handleResetCamera();
    } else if (nextNav === 'alerts') {
      setSeverityFilter('SEVERE');
      const severeSample = predictions.find(d => getSeverityMeta(d.stress_level).key === 'SEVERE');
      if (severeSample) {
        setSelectedPatchId(severeSample.patch_id);
        mapRef.current?.flyTo({
          center: [severeSample.lng, severeSample.lat],
          zoom: 13.6,
          pitch: is3D ? 52 : 0,
          duration: 600
        });
      }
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
          crs={boundsData.crs}
          apiStatus={apiStatus}
          tilingMeta={tilingMeta}
          isSyncing={isSyncing}
          onUploadGeoTiff={file => executeTiledScan(file)}
          onDownloadStitched={handleDownloadStitched}
          onExportPrescription={() => exportSeverePrescriptionCSV(predictions)}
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
                <div className="bento-map-title-group">
                  <h2 className="bento-card-title">3D Hyperspectral Risk Map</h2>
                  {tilingMeta && (
                    <span className="bento-tiling-badge">
                      {tilingMeta.total_tiles_processed} Tiles · {tilingMeta.peak_batch_ram_mb} MB RAM · {Math.round(tilingMeta.inference_and_stitch_ms)} ms
                    </span>
                  )}
                </div>

                <div className="bento-map-toolbar">
                  <button
                    type="button"
                    onClick={() => executeTiledScan(null)}
                    disabled={isSyncing}
                    className="bento-tool-pill"
                    title="Re-run windowed tiling & stitching on default raster"
                  >
                    {isSyncing ? 'Running…' : 'Re-Tile'}
                  </button>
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

                {statusToast && (
                  <div className={`bento-toast bento-toast--${statusToast.tone}`}>
                    {statusToast.message}
                  </div>
                )}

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

              <TimelineBar
                snapshots={timelineSnapshots}
                activeIndex={timelineIndex}
                isPlaying={isPlayingTimeline}
                isTimelineLive={isTimelineLive}
                onSelectIndex={handleSelectTimeline}
                onTogglePlay={() => setIsPlayingTimeline(prev => !prev)}
              />
            </section>

            <div className="bento-right-col">
              {fullRightMode ? (
                <RightDetailPanel
                  activeNav={activeNav}
                  onBackToDashboard={() => handleNavChange('dashboard')}
                  tilingMeta={tilingMeta}
                  boundsData={boundsData}
                  stats={stats}
                  totalAcres={TOTAL_ACRES}
                  activePatch={activePatch}
                  liveSpectrum={liveSpectrum}
                  liveAttention={liveAttention}
                  isLoadingPatch={isLoadingPatch}
                  severityFilter={severityFilter}
                  onSelectZone={handleSelectZone}
                  onDownloadStitched={handleDownloadStitched}
                />
              ) : (
                <>
                  <SpectralCard
                    activePatch={activePatch}
                    liveSpectrum={liveSpectrum}
                    isLoadingPatch={isLoadingPatch}
                  />
                  <AnalyticsCard
                    stats={stats}
                    totalAcres={TOTAL_ACRES}
                    activePatch={activePatch}
                    liveSpectrum={liveSpectrum}
                    liveAttention={liveAttention}
                    severityFilter={severityFilter}
                    onSelectZone={handleSelectZone}
                  />
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}