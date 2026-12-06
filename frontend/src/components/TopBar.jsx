import React from 'react';

export default function TopBar({ totalAcres, crs, onExportPrescription, onResetCamera }) {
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
        <span className="bento-model-pill">3D-CNN + ViT Hybrid</span>
        <span className="bento-pca-pill">PCA 200→30 · 98.07%</span>
        <button type="button" onClick={onResetCamera} className="bento-icon-btn" title="Recenter Map">
          ⌖
        </button>
        <button type="button" onClick={onExportPrescription} className="bento-export-btn">
          Export Prescription
        </button>
      </div>
    </header>
  );
}