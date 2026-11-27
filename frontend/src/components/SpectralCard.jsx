import React from 'react';
import { getSeverityMeta } from '../utils/severity';

export default function SpectralCard({ activePatch }) {
  const meta = getSeverityMeta(activePatch?.stress_level ?? 10);

  // Smooth reflectance paths across bands 0 -> 200 (Visible -> Red-Edge -> NIR -> SWIR)
  const healthyPath =
    'M 36 128 C 56 125, 68 124, 78 104 C 88 74, 98 62, 128 54 C 165 44, 200 32, 240 34 C 266 36, 286 42, 310 44';

  const activePath =
    meta.key === 'SEVERE'
      ? 'M 36 130 C 56 128, 68 126, 78 96 C 88 60, 108 54, 148 56 C 186 58, 214 62, 232 72 C 244 92, 248 114, 266 118 C 282 120, 296 124, 310 128'
      : meta.key === 'MODERATE'
      ? 'M 36 129 C 56 126, 68 125, 78 100 C 88 68, 104 58, 142 56 C 180 54, 214 56, 244 68 C 268 74, 290 78, 310 82'
      : healthyPath;

  return (
    <section className="bento-card bento-spectral-card">
      <div className="bento-card-header">
        <h2 className="bento-card-title">200-Band Spectral Signature</h2>
        <span className="bento-card-meta">
          {activePatch ? `Patch #${activePatch.patch_id}` : meta.zoneName}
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
        <svg viewBox="0 0 324 156" className="bento-chart-svg">
          {/* Gridlines & Y-Axis Labels */}
          {[
            { y: 24, label: '0.80' },
            { y: 54, label: '0.60' },
            { y: 84, label: '0.40' },
            { y: 114, label: '0.20' },
            { y: 136, label: '0.00' }
          ].map(row => (
            <g key={row.label}>
              <line
                x1="36"
                y1={row.y}
                x2="312"
                y2={row.y}
                stroke={row.label === '0.00' ? '#334155' : '#1e293b'}
                strokeWidth="1"
              />
              <text x="30" y={row.y + 3} textAnchor="end" fill="#64748b" fontSize="9">
                {row.label}
              </text>
            </g>
          ))}

          {/* Subtle NIR Diagnostic Band Shading (Bands 120-175) */}
          <rect x="200" y="20" width="76" height="116" fill="rgba(239, 68, 68, 0.06)" />

          {/* Healthy Reference Curve */}
          <path
            d={healthyPath}
            fill="none"
            stroke="#22c55e"
            strokeWidth="2"
            strokeLinecap="round"
            opacity="0.85"
          />

          {/* Active Zone / Patch Curve */}
          {meta.key !== 'HEALTHY' && (
            <path
              d={activePath}
              fill="none"
              stroke={meta.color}
              strokeWidth="2.4"
              strokeLinecap="round"
            />
          )}

          {/* X-Axis Spectral Band Ticks */}
          {[
            { x: 36, label: '0' },
            { x: 105, label: '50' },
            { x: 174, label: '100' },
            { x: 243, label: '150' },
            { x: 310, label: '200' }
          ].map(tick => (
            <text key={tick.label} x={tick.x} y="151" textAnchor="middle" fill="#64748b" fontSize="9">
              {tick.label}
            </text>
          ))}
        </svg>
      </div>

      <div className="bento-metrics-bar">
        <div className="bento-metric-cell">
          <span className="bento-metric-key">NDVI:</span>
          <span className="bento-metric-val">{meta.ndvi}</span>
        </div>
        <div className="bento-metric-cell">
          <span className="bento-metric-key">Red-Edge:</span>
          <span className="bento-metric-val">{meta.redEdgeShift}</span>
        </div>
        <div className="bento-metric-cell">
          <span className="bento-metric-key">ViT Conf:</span>
          <span className="bento-metric-val">{meta.confidence}</span>
        </div>
      </div>
    </section>
  );
}