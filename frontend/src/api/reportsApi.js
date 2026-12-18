import { requestJson } from './datasetsApi';

export function uploadReportFile(file) {
  const fd = new FormData();
  fd.append('report', file);
  return requestJson('/reports', { method: 'POST', body: fd });
}

export function fetchReports({ search = '', status = 'all', sort = 'newest', page = 1, limit = 20 } = {}) {
  const params = new URLSearchParams();
  if (search) params.set('search', search);
  if (status && status !== 'all') params.set('status', status);
  if (sort) params.set('sort', sort);
  params.set('page', String(page));
  params.set('limit', String(limit));
  return requestJson(`/reports?${params.toString()}`);
}

export function fetchReportById(reportId) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}`);
}

export function deleteReportById(reportId) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}`, { method: 'DELETE' });
}


export function extractReportById(reportId) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}/extract`, { method: 'POST' });
}

export function updateReportValues(reportId, values) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}/values`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ values })
  });
}

export function confirmReportById(reportId) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}/confirm`, { method: 'POST' });
}

export function fetchInterpretationProviderStatus() {
  return requestJson('/reports/interpretation/status');
}

export function testInterpretationProviderConnection() {
  return requestJson('/reports/interpretation/test-connection', { method: 'POST' });
}

export function generateReportInterpretation(reportId) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}/interpret`, { method: 'POST' });
}

export function fetchReportInterpretations(reportId) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}/interpretations`);
}

export function chatWithReport(reportId, question, conversationContext = []) {
  return requestJson(`/reports/${encodeURIComponent(reportId)}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, conversationContext })
  });
}

export function chatWithNirnay(question, conversationContext = []) {
  return requestJson('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, conversationContext })
  });
}

export function deleteReportInterpretation(reportId, interpretationId) {
  return requestJson(
    `/reports/${encodeURIComponent(reportId)}/interpretations/${encodeURIComponent(interpretationId)}`,
    { method: 'DELETE' }
  );
}
