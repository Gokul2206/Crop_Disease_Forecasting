import React, { useEffect, useState } from 'react';
import {
  getSeverityMeta,
  getChemicalAnomalies,
  exportPatchGeoJSON
} from '../utils/severity';

const SIDEBAR_FILES = {
  layers: {
    title: 'GIS Validation Report',
    fileName: 'gis_validation_report.txt',
    filePath: 'backend/docs/gis_validation_report.txt',
    url: '/backend-docs/gis_validation_report.txt',
    type: 'text'
  },
  spectral: {
    title: 'PCA Variance Plot (Week 1)',
    fileName: 'pca_variance_plot.png',
    filePath: 'backend/docs/pca_variance_plot.png',
    url: '/backend-docs/pca_variance_plot.png',
    type: 'image'
  },
  training: {
    title: 'Training Metrics Plot (Week 2)',
    fileName: 'training_metrics.png',
    filePath: 'backend/docs/training_metrics.png',
    url: '/backend-docs/training_metrics.png',
    type: 'image'
  },
  alerts: {
    title: 'Extraction Audit Report',
    fileName: 'extraction_audit_report.txt',
    filePath: 'backend/docs/extraction_audit_report.txt',
    url: '/backend-docs/extraction_audit_report.txt',
    type: 'text'
  }
};

const rowStyle = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: '8px',
  padding: '6px 10px',
  borderRadius: '6px',
  background: 'rgba(255, 255, 255, 0.05)',
  fontSize: '12px',
  marginBottom: '6px'
};

const boxStyle = {
  padding: '10px 12px',
  borderRadius: '8px',
  background: 'rgba(15, 23, 42, 0.75)',
  border: '1px solid rgba(148, 163, 184, 0.2)',
  marginBottom: '10px'
};

export default function ZoneRiskCard({
  activePatch,
  activeNav,
  analyticsSummary,
  fullRightMode = false,
  onBackToDashboard
}) {
  const [textContent, setTextContent] = useState('');
  const [loadingFile, setLoadingFile] = useState(false);
  const [fileError, setFileError] = useState('');

  const activeMeta = getSeverityMeta(activePatch?.stress_level ?? 10);
  const chemicals = getChemicalAnomalies(activePatch);
  const fileMeta = SIDEBAR_FILES[activeNav] || null;

  useEffect(() => {
    setFileError('');
    setTextContent('');

    if (!fileMeta || fileMeta.type !== 'text') {
      setLoadingFile(false);
      return;
    }

    let cancelled = false;
    setLoadingFile(true);

    fetch(fileMeta.url)
      .then(async res => {
        const rawText = await res.text();
        const looksLikeHtml =
          /^\s*<!doctype html/i.test(rawText) || /<html[\s>]/i.test(rawText);

        if (!res.ok || looksLikeHtml) {
          throw new Error(
            `Missing file at public${fileMeta.url} (got HTML fallback instead of ${fileMeta.fileName})`
          );
        }
        return rawText;
      })
      .then(cleanText => {
        if (!cancelled) {
          setTextContent(cleanText.trim() || '(File is empty)');
          setLoadingFile(false);
        }
      })
      .catch(err => {
        if (!cancelled) {
          setFileError(err.message);
          setLoadingFile(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeNav, fileMeta]);

  return (
    <section
      className="bento-card bento-zone-card"
      style={
        fullRightMode
          ? {
              flex: 1,
              height: '100%',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
              overflowY: 'auto'
            }
          : undefined
      }
    >
      <div>
        <div className="bento-card-header">
          <h2 className="bento-card-title">
            {fileMeta ? fileMeta.title : 'Chemical Anomalies & Action'}
          </h2>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {fullRightMode && onBackToDashboard && (
              <button
                type="button"
                onClick={onBackToDashboard}
                className="bento-inline-link"
                title="Return to Spectral & Chemical view"
              >
                ← Overview
              </button>
            )}
            {activePatch && (
              <button
                type="button"
                onClick={() => exportPatchGeoJSON(activePatch)}
                className="bento-inline-link"
                title="Download selected patch coordinates as GeoJSON"
              >
                Patch GeoJSON ↗
              </button>
            )}
          </div>
        </div>

        {fileMeta ? (
          <div style={{ marginTop: '8px', marginBottom: '10px' }}>
            <div style={boxStyle}>
              <div style={{ fontFamily: 'monospace', fontSize: '12px', fontWeight: 600 }}>
                {fileMeta.fileName}
              </div>
              <div style={{ fontFamily: 'monospace', fontSize: '10px', opacity: 0.7 }}>
                {fileMeta.filePath}
              </div>
            </div>

            {fileMeta.type === 'image' && (
              <div style={boxStyle}>
                {!fileError ? (
                  <img
                    src={fileMeta.url}
                    alt={fileMeta.fileName}
                    onError={() =>
                      setFileError(
                        `Image failed to load — verify ${fileMeta.fileName} is inside frontend/public/backend-docs/`
                      )
                    }
                    style={{
                      width: '100%',
                      maxHeight: fullRightMode ? '380px' : '190px',
                      objectFit: 'contain',
                      borderRadius: '4px',
                      display: 'block',
                      margin: '0 auto'
                    }}
                  />
                ) : (
                  <div style={{ fontSize: '11px', color: '#fca5a5' }}>
                    {fileError}
                  </div>
                )}
              </div>
            )}

            {fileMeta.type === 'text' && (
              <div style={boxStyle}>
                {loadingFile && (
                  <div style={{ fontSize: '12px', opacity: 0.75 }}>Loading file...</div>
                )}
                {!loadingFile && fileError && (
                  <div style={{ fontSize: '12px', color: '#fca5a5' }}>{fileError}</div>
                )}
                {!loadingFile && !fileError && (
                  <pre
                    style={{
                      margin: 0,
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                      fontSize: '12px',
                      lineHeight: 1.5,
                      maxHeight: fullRightMode ? '380px' : '180px',
                      overflowY: 'auto',
                      fontFamily: 'monospace'
                    }}
                  >
                    {textContent}
                  </pre>
                )}
              </div>
            )}
          </div>
        ) : (
          <div style={{ marginTop: '6px', marginBottom: '8px' }}>
            {analyticsSummary?.totalAcreageAtRisk != null && (
              <div style={rowStyle}>
                <span>Total Acreage at Risk</span>
                <strong style={{ fontFamily: 'monospace' }}>
                  {analyticsSummary.totalAcreageAtRisk} ac
                </strong>
              </div>
            )}

            {chemicals.map(chem => (
              <div key={chem.name} style={rowStyle}>
                <span>{chem.name}</span>
                <span style={{ fontFamily: 'monospace' }}>{chem.pct}%</span>
              </div>
            ))}
          </div>
        )}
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
    </section>
  );
}