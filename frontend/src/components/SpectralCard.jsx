import React, { useMemo } from 'react';
import { getSeverityMeta } from '../utils/severity';

function buildSvgPolyline(values, minVal, maxVal, xStart = 38, xEnd = 310, yTop = 22, yBottom = 132) {
  if (!values || values.length < 2) return '';
  const span = maxVal - minVal || 1;
  const xSpan = xEnd - xStart;
  const ySpan = yBottom - yTop;

  return values
    .map((val, idx) => {
      const x = xStart + (idx / (values.length - 1)) * xSpan;
      const norm = (val - minVal) / span;
      const y = yBottom - norm * ySpan;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

export default function SpectralCard({ activePatch, liveSpectrum, isLoadingPatch }) {
  const meta = getSeverityMeta(activePatch?.stress_level ?? 10);
  const specSource = liveSpectrum || activePatch;

  const chartModel = useMemo(() => {
    const patchVals = specSource?.patch_reflectance;
    const refVals = specSource?.healthy_reference;

    if (!Array.isArray(patchVals) || !Array.isArray(refVals) || patchVals.length < 3) {
      return { hasData: false, totalBands: 200 };
    }

    const allVals = [...patchVals, ...refVals];
    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const pad = (rawMax - rawMin) * 0.12 || 0.1;
    const minVal = rawMin - pad;
    const maxVal = rawMax + pad;

    const yTicks = [0, 0.25, 0.5, 0.75, 1].map(ratio => ({
      y: 132 - ratio * 110,
      label: (minVal + ratio * (maxVal - minVal)).toFixed(2)
    }));

    return {
      hasData: true,
      totalBands: specSource.total_bands || 200,
      healthyPoints: buildSvgPolyline(refVals, minVal, maxVal),
      patchPoints: buildSvgPolyline(patchVals, minVal, maxVal),
      yTicks
    };
  }, [specSource]);

  const ndviDisplay = specSource?.ndvi !== undefined ? Number(specSource.ndvi).toFixed(2) : meta.ndvi;
  const nirDisplay =
    specSource?.nir_delta_pct !== undefined
      ? `${specSource.nir_delta_pct > 0 ? '+' : ''}${Number(specSource.nir_delta_pct).toFixed(1)}%`
      : meta.redEdgeShift;
  const confDisplay =
    activePatch?.confidence !== undefined ? `${Number(activePatch.confidence).toFixed(1)}%` : meta.confidence;

  return (
    <section className="bento-card bento-spectral-card">
      <div className="bento-card-header">
        <h2 className="bento-card-title">{chartModel.totalBands}-Band Spectral Signature</h2>
        <span className="bento-card-meta">
          {isLoadingPatch
            ? 'Syncing…'
            : activePatch
            ? `Patch #${activePatch.patch_id}${liveSpectrum ? ' · Live' : ''}`
            : meta.zoneName}
        </span>
      </div>

      <div className="bento-spectral-legend">
        <span className="bento-leg-item">
          <span className="bento-leg-line bento-leg-line--green" /> Healthy Reference
        </span>
        <span className="bento-leg-item">
          <span className="bento-leg-line" style={{ background: meta.color }} /> {meta.label}
        </span>
      </div>

      <div className="bento-chart-wrap">
        <svg viewBox="0 0 324 152" className="bento-chart-svg">
          {/* NIR Diagnostic Drop Zone (Bands 120-165) */}
          <rect x="200" y="18" width="66" height="114" fill="rgba(239, 68, 68, 0.07)" />

          {(chartModel.hasData
            ? chartModel.yTicks
            : [
                { y: 22, label: '0.80' },
                { y: 50, label: '0.60' },
                { y: 78, label: '0.40' },
                { y: 105, label: '0.20' },
                { y: 132, label: '0.00' }
              ]
          ).map((row, idx) => (
            <g key={idx}>
              <line
                x1="38"
                y1={row.y}
                x2="312"
                y2={row.y}
                stroke={idx === 0 ? '#334155' : '#1e293b'}
                strokeWidth="1"
              />
              <text x="33" y={row.y + 3} textAnchor="end" fill="#64748b" fontSize="8.5">
                {row.label}
              </text>
            </g>
          ))}

          {chartModel.hasData && (
            <>
              <polyline
                points={chartModel.healthyPoints}
                fill="none"
                stroke="#22c55e"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
                opacity="0.82"
              />
              <polyline
                points={chartModel.patchPoints}
                fill="none"
                stroke={meta.color}
                strokeWidth="2.3"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </>
          )}

          {[0, 0.25, 0.5, 0.75, 1].map((ratio, idx) => (
            <text
              key={idx}
              x={38 + ratio * 272}
              y="147"
              textAnchor="middle"
              fill="#64748b"
              fontSize="8.5"
            >
              {Math.round(ratio * chartModel.totalBands)}
            </text>
          ))}
        </svg>
      </div>

      <div className="bento-metrics-bar">
        <div className="bento-metric-cell">
          <span className="bento-metric-key">NDVI:</span>
          <span className="bento-metric-val">{ndviDisplay}</span>
        </div>
        <div className="bento-metric-cell">
          <span className="bento-metric-key">NIR Δ:</span>
          <span className="bento-metric-val">{nirDisplay}</span>
        </div>
        <div className="bento-metric-cell">
          <span className="bento-metric-key">ViT Conf:</span>
          <span className="bento-metric-val">{confDisplay}</span>
        </div>
      </div>
    </section>
  );
}