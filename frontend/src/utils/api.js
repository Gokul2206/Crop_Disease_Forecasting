export const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

async function parseResponse(res, label) {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) detail = errBody.detail;
    } catch {
      // Keep status text fallback
    }
    throw new Error(`${label}: ${detail}`);
  }
  return res.json();
}

export async function runTiledInference({ file = null, stride = 16, batchSize = 16 } = {}) {
  const url = `${API_BASE}/api/predict-tiled?stride=${stride}&batch_size=${batchSize}`;
  const options = { method: 'POST' };

  if (file) {
    const formData = new FormData();
    formData.append('file', file);
    options.body = formData;
  }

  const res = await fetch(url, options);
  return parseResponse(res, 'Tiled inference failed');
}

export async function fetchPatchSpectrum(patchId) {
  const res = await fetch(`${API_BASE}/api/spectrum/${patchId}`);
  return parseResponse(res, 'Spectrum lookup failed');
}

export async function fetchPatchAttention(patchId) {
  const res = await fetch(`${API_BASE}/api/attention/${patchId}`);
  return parseResponse(res, 'ViT attention lookup failed');
}

export async function fetchHistoricalTimeline() {
  const res = await fetch(`${API_BASE}/api/timeline`);
  return parseResponse(res, 'Timeline fetch failed');
}

export function getStitchedMapUrl() {
  return `${API_BASE}/api/stitched-map`;
}