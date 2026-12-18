import { getApiBaseUrl, requestJson } from './datasetsApi';

export function fetchMlStatus() {
  return requestJson('/ml/status');
}

export function fetchMlAudit() {
  return requestJson('/ml/audit');
}

export function fetchMlResults() {
  return requestJson('/ml/results');
}

export function triggerMlTrain() {
  return requestJson('/ml/train', { method: 'POST' });
}

export function fetchMlModelMetrics(modelName) {
  return requestJson(`/ml/models/${encodeURIComponent(modelName)}/metrics`);
}

export function fetchMlModelConfusionMatrix(modelName) {
  return requestJson(`/ml/models/${encodeURIComponent(modelName)}/confusion-matrix`);
}


export function fetchMlReliabilityAudit() {
  return requestJson('/ml/reliability-audit');
}

export function triggerMlReliabilityAudit() {
  return requestJson('/ml/reliability-audit/run', { method: 'POST' });
}


export function fetchUncertaintyStatus() {
  return requestJson('/ml/uncertainty/status');
}

export function fetchUncertaintyResults() {
  return requestJson('/ml/uncertainty/results');
}

export function triggerUncertaintyEvaluate() {
  return requestJson('/ml/uncertainty/evaluate', { method: 'POST' });
}

export function predictWithUncertainty(payload) {
  return requestJson('/ml/uncertainty/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export function fetchBenchmarkDataset() {
  return requestJson('/ml/benchmark/dataset');
}

export function fetchBenchmarkExperiments() {
  return requestJson('/ml/benchmark/experiments');
}

export function fetchBenchmarkExperiment(experimentId) {
  return requestJson(`/ml/benchmark/experiments/${encodeURIComponent(experimentId)}`);
}

export function runBenchmarkExperimentApi(payload) {
  return requestJson('/ml/benchmark/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export function getBenchmarkExperimentExportUrl(experimentId) {
  return `${getApiBaseUrl()}/ml/benchmark/experiments/${encodeURIComponent(experimentId)}/export`;
}

export function fetchStage8bExperiments() {
  return requestJson('/ml/audit/experiments');
}

export function fetchStage8bAudit(experimentId) {
  return requestJson(`/ml/audit/experiments/${encodeURIComponent(experimentId)}`);
}

export function runStage8bAuditApi(experimentId, { useLlmVerifier = false } = {}) {
  return requestJson(`/ml/audit/experiments/${encodeURIComponent(experimentId)}/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ useLlmVerifier })
  });
}

export function submitStage8bClaimOverrideApi(experimentId, caseId, claimId, payload) {
  return requestJson(
    `/ml/audit/experiments/${encodeURIComponent(experimentId)}/cases/${encodeURIComponent(caseId)}/claims/${encodeURIComponent(claimId)}/review`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    }
  );
}

export function fetchStage8cComparisons() {
  return requestJson('/ml/compare/runs');
}

export function fetchStage8cComparison(comparisonId) {
  return requestJson(`/ml/compare/runs/${encodeURIComponent(comparisonId)}`);
}

export function runStage8cComparisonApi(payload = {}) {
  return requestJson('/ml/compare/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export function fetchStage8dRuns() {
  return requestJson('/ml/robustness/runs');
}

export function fetchStage8dRun(runId) {
  return requestJson(`/ml/robustness/runs/${encodeURIComponent(runId)}`);
}

export function fetchStage8dMetricDictionary() {
  return requestJson('/ml/robustness/metric-dictionary');
}

export function runStage8dValidationApi(payload = {}) {
  return requestJson('/ml/robustness/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
}

export function getStage8dJsonExportUrl(runId) {
  return `${getApiBaseUrl()}/ml/robustness/runs/${encodeURIComponent(runId)}/export.json`;
}

export function getStage8dCsvExportUrl(runId) {
  return `${getApiBaseUrl()}/ml/robustness/runs/${encodeURIComponent(runId)}/export.csv`;
}
