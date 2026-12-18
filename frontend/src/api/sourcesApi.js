import { requestJson } from './datasetsApi';

export function fetchSources({ search = '', publicationType = 'all', topic = 'all', ingestionStatus = 'all' } = {}) {
  const params = new URLSearchParams();
  if (search) params.set('search', search);
  if (publicationType && publicationType !== 'all') params.set('publicationType', publicationType);
  if (topic && topic !== 'all') params.set('topic', topic);
  if (ingestionStatus && ingestionStatus !== 'all') params.set('ingestionStatus', ingestionStatus);
  return requestJson(`/sources?${params.toString()}`);
}

export function createSourceRecord(payload) {
  return requestJson('/sources', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export function uploadKnowledgeDocument(formData) {
  return requestJson('/sources/upload', {
    method: 'POST',
    body: formData
  });
}

export function updateSourceRecord(sourceId, payload) {
  return requestJson(`/sources/${encodeURIComponent(sourceId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export function deleteSourceRecord(sourceId) {
  return requestJson(`/sources/${encodeURIComponent(sourceId)}`, { method: 'DELETE' });
}

export function reprocessSourceRecord(sourceId, options = {}) {
  return requestJson(`/sources/${encodeURIComponent(sourceId)}/reprocess`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(options)
  });
}

export function fetchSourceChunks(sourceId) {
  return requestJson(`/sources/${encodeURIComponent(sourceId)}/chunks`);
}

export function fetchKnowledgeIndexStatus() {
  return requestJson('/sources/index/status');
}

export function rebuildKnowledgeIndex() {
  return requestJson('/sources/index/rebuild', { method: 'POST' });
}

export function seedCuratedSources() {
  return requestJson('/sources/curated/seed', { method: 'POST' });
}

export function retrieveKnowledgeEvidence({ query, topK = 5, mode = 'vector', sourceId = null, topic = 'all' }) {
  return requestJson('/sources/retrieve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, topK, mode, sourceId, topic })
  });
}

export function fetchRetrievalEvaluation() {
  return requestJson('/sources/evaluate');
}

export function runRetrievalEvaluation() {
  return requestJson('/sources/evaluate', { method: 'POST' });
}
