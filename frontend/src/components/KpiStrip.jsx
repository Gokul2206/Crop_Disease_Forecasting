import React from 'react';

export default function KpiStrip({ stats, totalAcres, severityFilter, onFilterChange }) {
  const toggleFilter = key => {
    onFilterChange(severityFilter === key ? 'ALL' : key);
  };

  const atRiskAcres = stats.moderateAcres + stats.severeAcres;

  return (
    <section className="bento-kpi-strip" aria-label="Farm health metrics">
      <button
        type="button"
        onClick={() => onFilterChange('ALL')}
        className={`bento-kpi-card ${severityFilter === 'ALL' ? 'bento-kpi-card--selected' : ''}`}
      >
        <div className="bento-kpi-label">Acreage at Risk</div>
        <div className="bento-kpi-value">{atRiskAcres.toLocaleString()} ac</div>
        <div className="bento-kpi-sub">
          of {totalAcres.toLocaleString()} ac · {stats.total} patches
        </div>
      </button>

      <button
        type="button"
        onClick={() => toggleFilter('HEALTHY')}
        className={`bento-kpi-card ${severityFilter === 'HEALTHY' ? 'bento-kpi-card--selected' : ''}`}
      >
        <div className="bento-kpi-label">Healthy Canopy</div>
        <div className="bento-kpi-value">{stats.healthyPct}%</div>
        <div className="bento-kpi-sub">
          <span className="bento-dot bento-dot--green" /> ~{stats.healthyAcres} ac
        </div>
      </button>

      <button
        type="button"
        onClick={() => toggleFilter('MODERATE')}
        className={`bento-kpi-card ${severityFilter === 'MODERATE' ? 'bento-kpi-card--selected' : ''}`}
      >
        <div className="bento-kpi-label">Moderate Stress</div>
        <div className="bento-kpi-value">{stats.moderatePct}%</div>
        <div className="bento-kpi-sub">
          <span className="bento-dot bento-dot--yellow" /> ~{stats.moderateAcres} ac
        </div>
      </button>

      <button
        type="button"
        onClick={() => toggleFilter('SEVERE')}
        className={`bento-kpi-card bento-kpi-card--critical ${
          severityFilter === 'SEVERE' ? 'bento-kpi-card--selected-red' : ''
        }`}
      >
        <div className="bento-kpi-top">
          <span className="bento-kpi-label">Severe Blight</span>
          <span className="bento-warn-icon" aria-hidden="true">▲</span>
        </div>
        <div className="bento-kpi-value-row">
          <span className="bento-kpi-value bento-text-red">{stats.severePct}%</span>
          <span className="bento-kpi-horizon">3 Wks</span>
        </div>
        <div className="bento-kpi-sub">~{stats.severeAcres} ac critical</div>
      </button>
    </section>
  );
}