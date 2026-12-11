import React from 'react';

const STAGE_STYLES = {
  historical: { label: 'Historical', className: 'bento-stage-pill--hist' },
  current: { label: 'Live Scan', className: 'bento-stage-pill--curr' },
  forecast: { label: 'Forecast', className: 'bento-stage-pill--fore' }
};

export default function TimelineBar({
  snapshots,
  activeIndex,
  isPlaying,
  isTimelineLive,
  onSelectIndex,
  onTogglePlay
}) {
  if (!snapshots || snapshots.length === 0) return null;

  const current = snapshots[activeIndex] || snapshots[0];
  const stageMeta = STAGE_STYLES[current.stage] || STAGE_STYLES.current;
  const maxIdx = Math.max(snapshots.length - 1, 1);
  const progressPct = (activeIndex / maxIdx) * 100;

  return (
    <div className="bento-timeline-bar" aria-label="Historical blight progression timeline">
      <div className="bento-timeline-top">
        <div className="bento-timeline-left">
          <button
            type="button"
            onClick={onTogglePlay}
            className={`bento-play-btn ${isPlaying ? 'bento-play-btn--playing' : ''}`}
            title={isPlaying ? 'Pause progression' : 'Play 5-week progression'}
          >
            {isPlaying ? '❚❚' : '▶'}
          </button>

          <span className={`bento-stage-pill ${stageMeta.className}`}>
            {stageMeta.label}
          </span>

          <div className="bento-timeline-text">
            <span className="bento-timeline-title">
              {current.label} · {current.title}
            </span>
            <span className="bento-timeline-desc">{current.description}</span>
          </div>
        </div>

        <div className="bento-timeline-stats">
          <span className="bento-tl-stat">
            At Risk: <strong>{current.summary?.at_risk_acres ?? 0} ac</strong>
          </span>
          <span className="bento-tl-stat">
            Avg NDVI: <strong>{Number(current.summary?.avg_ndvi ?? 0).toFixed(2)}</strong>
          </span>
          <span className="bento-tl-source" title="Timeline data source">
            {isTimelineLive ? 'API' : 'Local'}
          </span>
        </div>
      </div>

      <div className="bento-timeline-track-wrap">
        <input
          type="range"
          min={0}
          max={maxIdx}
          step={1}
          value={activeIndex}
          onChange={e => onSelectIndex(Number(e.target.value))}
          className="bento-timeline-range"
          style={{
            background: `linear-gradient(90deg, #22d3ee 0%, #22d3ee ${progressPct}%, #202a3c ${progressPct}%, #202a3c 100%)`
          }}
          aria-label="Select scan week"
        />

        <div className="bento-timeline-stops">
          {snapshots.map((snap, idx) => {
            const isActive = idx === activeIndex;
            const isForecast = snap.stage === 'forecast';
            return (
              <button
                key={snap.id}
                type="button"
                onClick={() => onSelectIndex(idx)}
                className={`bento-tl-stop ${isActive ? 'bento-tl-stop--active' : ''} ${
                  isForecast ? 'bento-tl-stop--forecast' : ''
                }`}
              >
                <span className="bento-tl-stop-dot" />
                <span className="bento-tl-stop-lbl">{snap.label}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}