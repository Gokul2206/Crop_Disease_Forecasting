import React, { useState } from 'react';
import { getSeverityMeta, exportPatchGeoJSON } from '../utils/severity';

function getAnomalyStatus(severity) {
  if (severity >= 70) return { label: 'Critical', color: '#ef4444' };
  if (severity >= 35) return { label: 'Watch', color: '#f5b72f' };
  return { label: 'Normal', color: '#22c55e' };
}

export default function AnalyticsCard({
  stats,
  totalAcres,
  activePatch,
  severityFilter,
  onSelectZone
}) {
  const [tab, setTab] = useState('anomalies');
  const activeMeta = getSeverityMeta(activePatch?.stress_level ?? 10);

  const atRiskAcres = stats.severeAcres + stats.moderateAcres;
  const atRiskPct = ((atRiskAcres / Math.max(totalAcres, 1)) * 100).toFixed(1);

  const anomalies = activePatch?.chemical_anomalies || [];
  const vitAttn = activePatch?.vit_attention;
  const vitTokens = vitAttn?.tokens || [];
  const maxWeight = Math.max(...vitTokens.map(t => t.weight), 0.01);
  const topTokenNames = vitAttn?.top_tokens || [];

  // SVG Donut Geometry (r = 26 -> circumference ≈ 163.36)
  const radius = 26;
  const circ = 2 * Math.PI * radius;
  const sevLen = (Number(stats.severePct) / 100) * circ;
  const modLen = (Number(stats.moderatePct) / 100) * circ;
  const hltLen = Math.max(0, circ - sevLen - modLen);

  const zones = [
    {
      key: 'SEVERE',
      title: 'Zone 4A Core · Severe',
      sub: `${stats.severe} patches · ~${stats.severeAcres} ac`,
      badge: 'Severe',
      badgeClass: 'bento-zone-pill--red'
    },
    {
      key: 'MODERATE',
      title: 'Zone 4B Buffer · Moderate',
      sub: `${stats.moderate} patches · ~${stats.moderateAcres} ac`,
      badge: 'Moderate',
      badgeClass: 'bento-zone-pill--yellow'
    },
    {
      key: 'HEALTHY',
      title: 'Outer Canopy · Healthy',
      sub: `${stats.healthy} patches · ~${stats.healthyAcres} ac`,
      badge: 'Healthy',
      badgeClass: 'bento-zone-pill--green'
    }
  ];

  return (
    <section className="bento-card bento-zone-card">
      <div className="bento-card-header">
        <div className="bento-seg-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'anomalies'}
            onClick={() => setTab('anomalies')}
            className={`bento-seg-btn ${tab === 'anomalies' ? 'bento-seg-btn--active' : ''}`}
          >
            Risk &amp; Anomalies
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'vit'}
            onClick={() => setTab('vit')}
            className={`bento-seg-btn ${tab === 'vit' ? 'bento-seg-btn--active' : ''}`}
          >
            ViT Attention
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'actions'}
            onClick={() => setTab('actions')}
            className={`bento-seg-btn ${tab === 'actions' ? 'bento-seg-btn--active' : ''}`}
          >
            Actions
          </button>
        </div>

        {activePatch && (
          <button
            type="button"
            onClick={() => exportPatchGeoJSON(activePatch)}
            className="bento-inline-link"
            title="Export inspected patch as GeoJSON"
          >
            GeoJSON ↗
          </button>
        )}
      </div>

      {tab === 'anomalies' && (
        <div className="bento-analytics-body">
          {/* Chart 1: Total Acreage at Risk Donut Chart */}
          <div className="bento-donut-row">
            <div className="bento-donut-wrap" title={`${atRiskAcres} acres at risk`}>
              <svg viewBox="0 0 68 68" className="bento-donut-svg">
                <circle cx="34" cy="34" r={radius} fill="none" stroke="#1e293b" strokeWidth="8" />
                <circle
                  cx="34"
                  cy="34"
                  r={radius}
                  fill="none"
                  stroke="#ef4444"
                  strokeWidth="8"
                  strokeDasharray={`${sevLen} ${circ - sevLen}`}
                  strokeDashoffset="0"
                  transform="rotate(-90 34 34)"
                />
                <circle
                  cx="34"
                  cy="34"
                  r={radius}
                  fill="none"
                  stroke="#f5b72f"
                  strokeWidth="8"
                  strokeDasharray={`${modLen} ${circ - modLen}`}
                  strokeDashoffset={-sevLen}
                  transform="rotate(-90 34 34)"
                />
                <circle
                  cx="34"
                  cy="34"
                  r={radius}
                  fill="none"
                  stroke="#22c55e"
                  strokeWidth="8"
                  strokeDasharray={`${hltLen} ${circ - hltLen}`}
                  strokeDashoffset={-(sevLen + modLen)}
                  transform="rotate(-90 34 34)"
                />
              </svg>
              <div className="bento-donut-center">
                <span className="bento-donut-pct">{atRiskPct}%</span>
                <span className="bento-donut-sub">At Risk</span>
              </div>
            </div>

            <div className="bento-donut-meta">
              <div className="bento-risk-header">
                <span className="bento-sub-heading">Total Acreage at Risk</span>
                <span className="bento-risk-total">
                  <strong>{atRiskAcres.toLocaleString()} ac</strong> / {totalAcres.toLocaleString()}
                </span>
              </div>

              <div className="bento-donut-chips">
                <button
                  type="button"
                  onClick={() => onSelectZone('SEVERE')}
                  className={`bento-risk-chip ${severityFilter === 'SEVERE' ? 'bento-risk-chip--active' : ''}`}
                >
                  <span className="bento-dot bento-dot--red" /> Severe: {stats.severeAcres} ac
                </button>
                <button
                  type="button"
                  onClick={() => onSelectZone('MODERATE')}
                  className={`bento-risk-chip ${severityFilter === 'MODERATE' ? 'bento-risk-chip--active' : ''}`}
                >
                  <span className="bento-dot bento-dot--yellow" /> Moderate: {stats.moderateAcres} ac
                </button>
                <button
                  type="button"
                  onClick={() => onSelectZone('HEALTHY')}
                  className={`bento-risk-chip ${severityFilter === 'HEALTHY' ? 'bento-risk-chip--active' : ''}`}
                >
                  <span className="bento-dot bento-dot--green" /> Healthy: {stats.healthyAcres} ac
                </button>
              </div>
            </div>
          </div>

          {/* Chart 2: Specific Chemical Anomalies Detected */}
          <div className="bento-chem-block">
            <div className="bento-risk-header">
              <span className="bento-sub-heading">Chemical Anomalies Detected</span>
              <span className="bento-chem-tag" style={{ color: activeMeta.color }}>
                {activeMeta.zoneName} · #{activePatch?.patch_id ?? 0}
              </span>
            </div>

            <div className="bento-chem-list">
              {anomalies.map(item => {
                const status = getAnomalyStatus(item.severity);
                return (
                  <div key={item.id} className="bento-chem-row">
                    <div className="bento-chem-top">
                      <span className="bento-chem-name">
                        {item.name} <span className="bento-chem-band">{item.band}</span>
                      </span>
                      <span className="bento-chem-right">
                        <span className="bento-chem-badge" style={{ color: status.color }}>
                          {status.label}
                        </span>
                        <span className="bento-chem-val" style={{ color: status.color }}>
                          {item.reading}
                        </span>
                      </span>
                    </div>
                    <div className="bento-chem-track">
                      <div
                        className="bento-chem-fill"
                        style={{ width: `${Math.max(4, item.severity)}%`, background: status.color }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {tab === 'vit' && (
        <div className="bento-analytics-body">
          <div className="bento-risk-header">
            <span className="bento-sub-heading">ViT Cross-Spectrum Attention</span>
            <span className="bento-card-meta">Patch #{activePatch?.patch_id ?? 0}</span>
          </div>

          <div className="bento-vit-chart">
            {vitTokens.map(t => {
              const heightPct = Math.max(8, (t.weight / maxWeight) * 100);
              const isPeak = t.token === topTokenNames[0];
              const isTop3 = topTokenNames.includes(t.token);
              const barColor = isPeak ? '#ef4444' : isTop3 ? '#22d3ee' : '#3b82f6';
              return (
                <div
                  key={t.token}
                  className="bento-vit-col"
                  title={`${t.token} (${t.pca_bands}): ${(t.weight * 100).toFixed(1)}% weight`}
                >
                  <div className="bento-vit-bar-wrap">
                    <div
                      className="bento-vit-bar"
                      style={{ height: `${heightPct}%`, background: barColor }}
                    />
                  </div>
                  <span className="bento-vit-lbl">{t.token}</span>
                </div>
              );
            })}
          </div>

          <div className="bento-vit-summary">
            <div className="bento-vit-stat">
              <span className="bento-metric-key">Top Tokens:</span>
              <span className="bento-metric-val">{topTokenNames.join(', ')}</span>
            </div>
            <div className="bento-vit-stat">
              <span className="bento-metric-key">Entropy:</span>
              <span className="bento-metric-val">{vitAttn?.entropy?.toFixed(2) ?? '—'}</span>
            </div>
          </div>

          <p className="bento-vit-note">
            Self-attention correlates 15 compressed spectral groups (PCA 1–30) simultaneously to flag pre-symptomatic NIR &amp; Red-Edge blight signatures.
          </p>
        </div>
      )}

      {tab === 'actions' && (
        <div className="bento-actions-body">
          <div className="bento-zone-list">
            {zones.map(z => {
              const isActive = severityFilter === z.key || activeMeta.key === z.key;
              return (
                <button
                  key={z.key}
                  type="button"
                  onClick={() => onSelectZone(z.key)}
                  className={`bento-zone-row ${isActive ? 'bento-zone-row--active' : ''}`}
                >
                  <div className="bento-zone-text">
                    <span className="bento-zone-name">{z.title}</span>
                    <span className="bento-zone-sub">{z.sub}</span>
                  </div>
                  <span className={`bento-zone-pill ${z.badgeClass}`}>{z.badge}</span>
                </button>
              );
            })}
          </div>

          <div
            className="bento-dispatch-box"
            style={{
              borderColor: activeMeta.badgeBorder,
              background: activeMeta.badgeBg
            }}
          >
            <div className="bento-dispatch-title" style={{ color: activeMeta.color }}>
              {activeMeta.actionTitle}
            </div>
            <p className="bento-dispatch-text">{activeMeta.action}</p>
            {activePatch && (
              <div className="bento-dispatch-gps">
                Target GPS: {Number(activePatch.lat).toFixed(5)}°N, {Number(activePatch.lng).toFixed(5)}°E
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}