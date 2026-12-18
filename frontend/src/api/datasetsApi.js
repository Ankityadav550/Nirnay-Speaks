function normalizeApiBase(raw) {
  const trimmed = String(raw || '').trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  return trimmed.endsWith('/api') ? trimmed : `${trimmed}/api`;
}

const EXPLICIT_API_URL = normalizeApiBase(
  import.meta.env.VITE_API_URL || (import.meta.env.PROD ? import.meta.env.VITE_BACKEND_URL : '')
);
const CANDIDATE_API_BASES = EXPLICIT_API_URL
  ? [EXPLICIT_API_URL]
  : import.meta.env.PROD
    ? ['/api']
    : ['/api', 'http://127.0.0.1:8000/api', 'http://127.0.0.1:8001/api'];

import { buildAuthHeaders, getStoredToken } from '../utils/authStorage';

let resolvedApiBase = EXPLICIT_API_URL || null;
let unauthorizedHandler = null;

export function getApiBaseUrl() {
  return resolvedApiBase || CANDIDATE_API_BASES[0];
}

export function setUnauthorizedHandler(fn) {
  unauthorizedHandler = typeof fn === 'function' ? fn : null;
}

async function probeApiBase() {
  if (resolvedApiBase) return resolvedApiBase;

  for (const base of CANDIDATE_API_BASES) {
    try {
      const response = await fetch(`${base}/health`);
      if (!response.ok) continue;
      const data = await response.json();
      if (data?.service === 'Nirnay Speak API') {
        resolvedApiBase = base;
        return base;
      }
    } catch {
      // Try next candidate port
    }
  }

  return CANDIDATE_API_BASES[0];
}

export async function requestJson(path, options = {}) {
  const base = await probeApiBase();
  const { skipAuth = false, skipUnauthorizedHandler = false, headers: customHeaders, ...rest } = options;
  const token = skipAuth ? '' : getStoredToken();
  const headers = buildAuthHeaders(customHeaders, token);

  const response = await fetch(`${base}${path}`, {
    ...rest,
    headers
  });

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (response.status === 401 && !skipUnauthorizedHandler && unauthorizedHandler) {
    unauthorizedHandler();
  }

  if (!response.ok) {
    const err = new Error(data?.message || data?.detail || `Request failed (${response.status})`);
    err.status = response.status;
    err.code = data?.code;
    throw err;
  }
  return data;
}

export async function fetchHealth() {
  resolvedApiBase = EXPLICIT_API_URL || null;
  return requestJson('/health', { skipAuth: true, skipUnauthorizedHandler: true });
}

export function fetchDatasetsOverview() {
  return requestJson('/datasets/overview', { skipAuth: true, skipUnauthorizedHandler: true });
}

export function fetchDatasetAnalysis(datasetId) {
  return requestJson(`/datasets/${encodeURIComponent(datasetId)}/analysis`, {
    skipAuth: true,
    skipUnauthorizedHandler: true
  });
}

export function uploadSampleReport(file) {
  const fd = new FormData();
  fd.append('report', file);
  return requestJson('/reports', { method: 'POST', body: fd });
}
