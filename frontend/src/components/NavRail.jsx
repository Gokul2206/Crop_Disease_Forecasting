import React from 'react';

export default function NavRail({ activeNav, onNavChange, severeCount }) {
  const items = [
    {
      id: 'dashboard',
      label: 'All Zones & Chemical Anomalies',
      icon: (
        <svg viewBox="0 0 24 24" className="bento-rail-svg">
          <path d="M3 10.5L12 3l9 7.5" />
          <path d="M5 9.5V20h14V9.5" />
        </svg>
      )
    },
    {
      id: 'layers',
      label: 'GIS Validation & GeoTIFF Bounds',
      icon: (
        <svg viewBox="0 0 24 24" className="bento-rail-svg">
          <polygon points="12 2 2 7 12 12 22 7 12 2" />
          <polyline points="2 12 12 17 22 12" />
          <polyline points="2 17 12 22 22 17" />
        </svg>
      )
    },
    {
      id: 'spectral',
      label: 'PCA Variance Plot (Week 1)',
      icon: (
        <svg viewBox="0 0 24 24" className="bento-rail-svg">
          <polyline points="3 17 9 11 13 15 21 7" />
          <polyline points="17 7 21 7 21 11" />
        </svg>
      )
    },
    {
      id: 'training',
      label: 'Training Metrics Plot (Week 2)',
      icon: (
        <svg viewBox="0 0 24 24" className="bento-rail-svg">
          <rect x="3" y="4" width="18" height="16" rx="2" />
          <line x1="8" y1="9" x2="16" y2="9" />
          <line x1="8" y1="13" x2="14" y2="13" />
        </svg>
      )
    },
    {
      id: 'alerts',
      label: `${severeCount} Severe Patches & Extraction Audit`,
      badge: severeCount,
      icon: (
        <svg viewBox="0 0 24 24" className="bento-rail-svg">
          <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
          <path d="M13.73 21a2 2 0 0 1-3.46 0" />
        </svg>
      )
    }
  ];

  return (
    <aside className="bento-rail" aria-label="Primary navigation">
      <div className="bento-rail-logo" title="TerraSpectra">
        <svg viewBox="0 0 24 24" className="bento-logo-svg">
          <polygon
            points="12 3 21 19 3 19"
            fill="rgba(239, 68, 68, 0.25)"
            stroke="#ef4444"
            strokeWidth="1.8"
          />
          <circle cx="12" cy="14" r="2.2" fill="#f8fafc" />
        </svg>
      </div>

      <nav className="bento-rail-nav">
        {items.map(item => (
          <button
            key={item.id}
            type="button"
            onClick={() => onNavChange(item.id)}
            className={`bento-rail-btn ${activeNav === item.id ? 'bento-rail-btn--active' : ''}`}
            title={item.label}
          >
            {item.icon}
            {item.badge > 0 && <span className="bento-rail-dot" />}
          </button>
        ))}
      </nav>

      <div className="bento-rail-footer">
        <button
          type="button"
          onClick={() => onNavChange('reset')}
          className="bento-rail-btn"
          title="Reset Dashboard View"
        >
          <svg viewBox="0 0 24 24" className="bento-rail-svg">
            <polyline points="1 4 1 10 7 10" />
            <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
          </svg>
        </button>
      </div>
    </aside>
  );
}