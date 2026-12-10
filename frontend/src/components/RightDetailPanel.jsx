import React, { useEffect, useState } from 'react';
import SpectralCard from './SpectralCard';
import AnalyticsCard from './AnalyticsCard';

const VIEW_TITLES = {
  layers: 'GIS Validation & Windowed Tiling Audits',
  spectral: 'Spectral Curves, PCA & ViT Attention Plots',
  training: 'Model Training & ViT Ablation Reports',
  alerts: 'Critical Blight Risk & Dispatch Queue'
};

function AuditTextCard({ title, fileUrl }) {
  const [content, setContent] = useState('Loading audit report…');

  useEffect(() => {
    let cancelled = false;
    fetch(fileUrl)
      .then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.text();
      })
      .then(text => {
        if (!cancelled) setContent(text.trim());
      })
      .catch(() => {
        if (!cancelled) setContent(`Report not found at ${fileUrl}. Copy docs into frontend/public/backend-docs/.`);
      });

    return () => {
      cancelled = true;
    };
  }, [fileUrl]);

  return (
    <div className="bento-detail-block">
      <div className="bento-detail-block-title">{title}</div>
      <pre className="bento-audit-pre">{content}</pre>
    </div>
  );
}

function PlotCard({ title, caption, src }) {
  const [failed, setFailed] = useState(false);

  return (
    <div className="bento-detail-block">
      <div className="bento-detail-block-head">
        <span className="bento-detail-block-title">{title}</span>
        {caption && <span className="bento-detail-caption">{caption}</span>}
      </div>
      {failed ? (
        <div className="bento-plot-missing">
          Plot not found at <code>{src}</code>
        </div>
      ) : (
        <a href={src} target="_blank" rel="noreferrer" className="bento-plot-link" title="Open full resolution">
          <img
            src={src}
            alt={title}
            className="bento-plot-img"
            onError={() => setFailed(true)}
          />
        </a>
      )}
    </div>
  );
}

export default function RightDetailPanel({
  activeNav,
  onBackToDashboard,
  tilingMeta,
  boundsData,
  stats,
  totalAcres,
  activePatch,
  liveSpectrum,
  liveAttention,
  isLoadingPatch,
  severityFilter,
  onSelectZone,
  onDownloadStitched
}) {
  return (
    <section className="bento-card bento-detail-panel">
      <div className="bento-card-header">
        <h2 className="bento-card-title">{VIEW_TITLES[activeNav] || 'Analytics Detail'}</h2>
        <button
          type="button"
          onClick={onBackToDashboard}
          className="bento-back-btn"
        >
          ← Split View
        </button>
      </div>

      <div className="bento-detail-scroll">
        {activeNav === 'layers' && (
          <>
            <div className="bento-detail-block">
              <div className="bento-detail-block-head">
                <span className="bento-detail-block-title">Windowed Tiling &amp; GeoTIFF Telemetry</span>
                {tilingMeta && (
                  <button type="button" onClick={onDownloadStitched} className="bento-inline-link">
                    Download .tif ↓
                  </button>
                )}
              </div>
              <div className="bento-kv-grid">
                <div className="bento-kv-item">
                  <span className="bento-kv-k">CRS Projection</span>
                  <span className="bento-kv-v">{tilingMeta?.crs || boundsData?.crs || 'EPSG:4326'}</span>
                </div>
                <div className="bento-kv-item">
                  <span className="bento-kv-k">Tiles Streamed</span>
                  <span className="bento-kv-v">
                    {tilingMeta ? `${tilingMeta.total_tiles_processed} (${tilingMeta.overlap_pct}% ovlp)` : '225 (50% ovlp)'}
                  </span>
                </div>
                <div className="bento-kv-item">
                  <span className="bento-kv-k">Peak Batch RAM</span>
                  <span className="bento-kv-v">
                    {tilingMeta ? `${tilingMeta.peak_batch_ram_mb} MB` : '1.875 MB'}
                  </span>
                </div>
                <div className="bento-kv-item">
                  <span className="bento-kv-k">Stitch Latency</span>
                  <span className="bento-kv-v">
                    {tilingMeta ? `${Math.round(tilingMeta.inference_and_stitch_ms)} ms` : '—'}
                  </span>
                </div>
              </div>
            </div>

            <PlotCard
              title="Stitched GeoTIFF Risk Preview"
              caption="225 overlapping 32×32 tiles · EPSG:4326"
              src="/backend-docs/stitched_risk_preview.png"
            />
            <AuditTextCard
              title="GIS Projection Validation Report"
              fileUrl="/backend-docs/gis_validation_report.txt"
            />
            <AuditTextCard
              title="3D Tensor Extraction & Memory Audit"
              fileUrl="/backend-docs/extraction_audit_report.txt"
            />
          </>
        )}

        {activeNav === 'spectral' && (
          <>
            <SpectralCard
              activePatch={activePatch}
              liveSpectrum={liveSpectrum}
              isLoadingPatch={isLoadingPatch}
            />
            <PlotCard
              title="PCA Dimensionality Reduction (200 → 30 Bands)"
              caption="98.07% variance retained"
              src="/backend-docs/pca_variance_plot.png"
            />
            <PlotCard
              title="ViT Cross-Spectrum Self-Attention Heatmap"
              caption="15×15 spectral token correlations"
              src="/backend-docs/vit_attention_heatmap.png"
            />
          </>
        )}

        {activeNav === 'training' && (
          <>
            <PlotCard
              title="3D-CNN + ViT Training & Validation Metrics"
              caption="35 epochs · AdamW + Spectral Masking"
              src="/backend-docs/training_metrics.png"
            />
            <AuditTextCard
              title="3D-CNN vs. Hybrid 3D-CNN + ViT Ablation Audit"
              fileUrl="/backend-docs/vit_ablation_report.txt"
            />
            <PlotCard
              title="ViT Cross-Spectrum Attention Distribution"
              caption="[CLS] token weights"
              src="/backend-docs/vit_attention_heatmap.png"
            />
          </>
        )}

        {activeNav === 'alerts' && (
          <>
            <AnalyticsCard
              stats={stats}
              totalAcres={totalAcres}
              activePatch={activePatch}
              liveSpectrum={liveSpectrum}
              liveAttention={liveAttention}
              severityFilter={severityFilter}
              onSelectZone={onSelectZone}
            />
            <SpectralCard
              activePatch={activePatch}
              liveSpectrum={liveSpectrum}
              isLoadingPatch={isLoadingPatch}
            />
          </>
        )}
      </div>
    </section>
  );
}