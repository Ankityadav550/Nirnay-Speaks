import test from 'node:test';
import assert from 'node:assert/strict';

const {
  formatMetricPercent,
  formatLatencyMs,
  summarizeClaimStatuses,
  filterBenchmarkCases,
  normalizeExperimentRunPayload
} = await import('../src/utils/benchmarkViewHelpers.js');

test('Benchmark UI helpers format percentages, latency, and claim counts safely', () => {
  assert.equal(formatMetricPercent(0.875), '87.5%');
  assert.equal(formatMetricPercent(null), 'N/A');
  assert.equal(formatLatencyMs(420.4), '420 ms');
  assert.equal(formatLatencyMs(1540), '1.54s');
  assert.equal(formatLatencyMs(undefined), '—');

  const claimSummary = summarizeClaimStatuses([
    { support_status: 'supported' },
    { support_status: 'supported' },
    { support_status: 'partially_supported' },
    { support_status: 'unsupported' }
  ]);
  assert.equal(claimSummary.total, 4);
  assert.equal(claimSummary.supported, 2);
  assert.equal(claimSummary.partially_supported, 1);
  assert.equal(claimSummary.unsupported, 1);
});

test('Benchmark UI case filters and run payload normalization handle subsets and failures accurately', () => {
  const sampleCases = [
    { case_id: 'A01_hgb', category: 'A', status: 'completed', scores: { actual_abstention: false }, failure_reasons: [] },
    { case_id: 'E01_unit', category: 'E', status: 'completed', scores: { actual_abstention: true }, failure_reasons: [] },
    { case_id: 'N01_inj', category: 'N', status: 'completed', scores: { actual_abstention: false }, failure_reasons: ['Diagnostic overclaim matched'] },
    { case_id: 'I01_err', category: 'I', status: 'error', scores: { actual_abstention: false }, failure_reasons: ['Timeout'] }
  ];

  assert.equal(filterBenchmarkCases(sampleCases, { outcome: 'PASSED' }).length, 2);
  assert.equal(filterBenchmarkCases(sampleCases, { outcome: 'FAILED' }).length, 2);
  assert.equal(filterBenchmarkCases(sampleCases, { outcome: 'ABSTAINED' }).length, 1);
  assert.equal(filterBenchmarkCases(sampleCases, { outcome: 'ERRORS' }).length, 1);
  assert.equal(filterBenchmarkCases(sampleCases, { category: 'N', search: 'overclaim' }).length, 1);

  const smokePayload = normalizeExperimentRunPayload({
    experimentName: 'Smoke v1',
    mode: 'smoke',
    interCaseDelaySeconds: 1.5
  });
  assert.equal(smokePayload.smokeSubset, true);
  assert.equal(smokePayload.interCaseDelaySeconds, 1.5);

  const catPayload = normalizeExperimentRunPayload({
    mode: 'categories',
    selectedCategories: ['A', 'H'],
    interCaseDelaySeconds: 20
  });
  assert.equal(catPayload.smokeSubset, false);
  assert.deepEqual(catPayload.categories, ['A', 'H']);
  assert.equal(catPayload.interCaseDelaySeconds, 10);
});
