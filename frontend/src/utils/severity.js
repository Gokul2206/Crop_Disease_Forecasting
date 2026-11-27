export const TOTAL_ACRES = 1000;

export function getSeverityMeta(score) {
  if (score >= 8) {
    return {
      key: 'SEVERE',
      zoneName: 'Zone 4A Core',
      label: 'Severe Fungal Blight',
      shortLabel: 'Severe',
      color: '#ff4d4d',
      badgeBg: 'rgba(239, 68, 68, 0.2)',
      badgeBorder: 'rgba(239, 68, 68, 0.45)',
      ndvi: '0.31',
      redEdgeShift: '-14.2 nm',
      confidence: '96.4%',
      actionTitle: 'Preventative Fungicide Dispatch',
      action:
        'Recommended Action: Dispatch targeted preventative fungicide to this sector within 72 hours.'
    };
  }
  if (score >= 4) {
    return {
      key: 'MODERATE',
      zoneName: 'Zone 4B Buffer',
      label: 'Moderate Crop Stress',
      shortLabel: 'Moderate',
      color: '#f5b72f',
      badgeBg: 'rgba(245, 183, 47, 0.18)',
      badgeBorder: 'rgba(245, 183, 47, 0.45)',
      ndvi: '0.58',
      redEdgeShift: '-5.8 nm',
      confidence: '91.8%',
      actionTitle: 'Agronomic Buffer Inspection',
      action:
        'Recommended Action: Schedule soil moisture & nitrogen sampling; prioritize next satellite pass.'
    };
  }
  return {
    key: 'HEALTHY',
    zoneName: 'Outer Canopy',
    label: 'Healthy Canopy',
    shortLabel: 'Healthy',
    color: '#22c55e',
    badgeBg: 'rgba(34, 197, 94, 0.18)',
    badgeBorder: 'rgba(34, 197, 94, 0.45)',
    ndvi: '0.84',
    redEdgeShift: '+0.4 nm',
    confidence: '98.9%',
    actionTitle: 'Baseline Canopy Optimal',
    action:
      'Recommended Action: No chemical intervention required. Maintain standard irrigation cycle.'
  };
}

export function getChemicalAnomalies(patch) {
  const score = patch?.stress_level ?? 0;
  if (score >= 8) {
    return [
      { name: 'Chlorophyll Loss (Red 60–90)', level: 'High', pct: 88 },
      { name: 'NIR Canopy Drop (120–180)', level: 'High', pct: 92 },
      { name: 'Fungal Blight Marker', level: 'Detected', pct: 85 }
    ];
  }
  if (score >= 4) {
    return [
      { name: 'NIR Canopy Drop (120–180)', level: 'Moderate', pct: 64 },
      { name: 'Nitrogen / Moisture Drift', level: 'Watch', pct: 52 }
    ];
  }
  return [
    { name: 'No Chemical Anomaly Detected', level: 'Normal', pct: 12 }
  ];
}

export function findNearestPatch(data, lng, lat) {
  let best = data[0];
  let bestDist = Infinity;
  for (const pt of data) {
    const d = (pt.lng - lng) ** 2 + (pt.lat - lat) ** 2;
    if (d < bestDist) {
      bestDist = d;
      best = pt;
    }
  }
  return best;
}

function triggerDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function exportSeverePrescriptionCSV(allData) {
  const flagged = allData.filter(d => d.stress_level >= 8);
  const header = 'patch_id,zone,latitude,longitude,stress_level,classification,recommended_action';
  const rows = flagged.map(d => {
    const meta = getSeverityMeta(d.stress_level);
    return `${d.patch_id},"${meta.zoneName}",${d.lat},${d.lng},${d.stress_level},"${meta.label}","${meta.action}"`;
  });
  triggerDownload(
    [header, ...rows].join('\n'),
    'terraspectra_zone4_prescription.csv',
    'text/csv;charset=utf-8;'
  );
}

export function exportPatchGeoJSON(patch) {
  const meta = getSeverityMeta(patch.stress_level);
  const feature = {
    type: 'Feature',
    properties: {
      patch_id: patch.patch_id,
      zone: meta.zoneName,
      classification: meta.label,
      stress_level: patch.stress_level,
      ndvi: Number(meta.ndvi),
      red_edge_shift: meta.redEdgeShift,
      model: 'TerraSpectra 3D-CNN + ViT Hybrid'
    },
    geometry: {
      type: 'Point',
      coordinates: [patch.lng, patch.lat]
    }
  };
  triggerDownload(
    JSON.stringify(feature, null, 2),
    `terraspectra_patch_${patch.patch_id}.geojson`,
    'application/geo+json'
  );
}