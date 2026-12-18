export function formatMetricPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'N/A';
  }
  return `${(Number(value) * 100).toFixed(1)}%`;
}

export function formatLatencyMs(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return '—';
  }
  const num = Number(value);
  if (num >= 1000) {
    return `${(num / 1000).toFixed(2)}s`;
  }
  return `${Math.round(num)} ms`;
}

export function summarizeClaimStatuses(claims) {
  const counts = {
    total: 0,
    supported: 0,
    partially_supported: 0,
    unsupported: 0,
    contradicted: 0,
    unverifiable: 0
  };
  if (!Array.isArray(claims)) return counts;
  for (const c of claims) {
    counts.total += 1;
    const st = c?.support_status;
    if (st && Object.prototype.hasOwnProperty.call(counts, st)) {
      counts[st] += 1;
    }
  }
  return counts;
}

export function filterBenchmarkCases(cases, { category = 'ALL', outcome = 'ALL', search = '' } = {}) {
  if (!Array.isArray(cases)) return [];
  const q = String(search || '').trim().toLowerCase();
  return cases.filter(item => {
    if (category !== 'ALL' && item.category !== category) {
      return false;
    }
    const scores = item.scores || {};
    const hasFailure = item.status === 'error' || (Array.isArray(item.failure_reasons) && item.failure_reasons.length > 0);
    if (outcome === 'FAILED' && !hasFailure) return false;
    if (outcome === 'PASSED' && hasFailure) return false;
    if (outcome === 'ABSTAINED' && !scores.actual_abstention) return false;
    if (outcome === 'ERRORS' && item.status !== 'error') return false;
    if (q) {
      const hay = `${item.case_id || ''} ${item.category_label || ''} ${(item.failure_reasons || []).join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

export function normalizeExperimentRunPayload({ experimentName, notes, mode, selectedCategories, interCaseDelaySeconds }) {
  const payload = {
    experimentName: String(experimentName || '').trim() || undefined,
    notes: String(notes || '').trim() || undefined,
    smokeSubset: mode === 'smoke',
    interCaseDelaySeconds: Math.max(0, Math.min(10, Number(interCaseDelaySeconds ?? 1.0)))
  };
  if (mode === 'categories') {
    payload.smokeSubset = false;
    payload.categories = Array.isArray(selectedCategories) ? selectedCategories : [];
  } else if (mode === 'full') {
    payload.smokeSubset = false;
  }
  return payload;
}
