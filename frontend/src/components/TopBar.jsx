import React, { useRef } from 'react';

export default function TopBar({
  totalAcres,
  crs,
  apiStatus,
  tilingMeta,
  isSyncing,
  onUploadGeoTiff,
  onDownloadStitched,
  onExportPrescription,
  onResetCamera
}) {
  const fileInputRef = useRef(null);
  const isLive = apiStatus === 'live';

  const handleFileChange = event => {
    const selected = event.target.files?.[0];
    if (selected) {
      onUploadGeoTiff(selected);
    }
    event.target.value = '';
  };

  return (
    <header className="bento-topbar">
      <div className="bento-topbar-left">
        <span className="bento-brand">TerraSpectra</span>
        <span className="bento-sep">|</span>
        <span className="bento-subtitle">
          Central Valley · Sector 4 · {totalAcres.toLocaleString()} ac
        </span>
        <span className="bento-crs-tag">{crs}</span>
      </div>

      <div className="bento-topbar-right">
        <span
          className={`bento-api-pill ${isLive ? 'bento-api-pill--live' : 'bento-api-pill--offline'}`}
          title={
            isLive
              ? `FastAPI live on ${(tilingMeta?.device || 'cpu').toUpperCase()} · ${tilingMeta?.total_tiles_processed ?? 0} tiles stitched`
              : 'FastAPI offline — showing Week 3 local snapshot'
          }
        >
          <span className={`bento-api-dot ${isLive ? 'bento-api-dot--live' : ''}`} />
          {isSyncing
            ? 'Tiling & Stitching…'
            : isLive
            ? `LIVE ${(tilingMeta?.device || 'CPU').toUpperCase()} · ${tilingMeta?.total_tiles_processed ?? 225} Tiles`
            : 'Local Snapshot'}
        </span>

        <input
          ref={fileInputRef}
          type="file"
          accept=".tif,.tiff"
          onChange={handleFileChange}
          style={{ display: 'none' }}
        />

        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={isSyncing}
          className="bento-action-btn"
          title="Upload a 30-band PCA or 200-band raw GeoTIFF for live windowed tiling"
        >
          Upload GeoTIFF
        </button>

        <button
          type="button"
          onClick={onDownloadStitched}
          disabled={!isLive || isSyncing}
          className="bento-action-btn"
          title="Download unified 3-band stitched risk GeoTIFF (EPSG:4326)"
        >
          Stitched .tif ↓
        </button>

        <button
          type="button"
          onClick={onResetCamera}
          className="bento-icon-btn"
          title="Recenter Map"
        >
          ⌖
        </button>

        <button
          type="button"
          onClick={onExportPrescription}
          className="bento-export-btn"
        >
          Export CSV
        </button>
      </div>
    </header>
  );
}