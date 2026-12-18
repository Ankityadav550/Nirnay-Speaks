import test from 'node:test';
import assert from 'node:assert/strict';

const {
  computeInterpretationUiState,
  sanitizeExternalCitationUrl,
  OVERALL_STATUS_META
} = await import('../src/utils/interpretationViewHelpers.js');

test('Interpretation UI state handles confirmation gate, loading, empty, stale, and provider unavailable cleanly', () => {
  // Unconfirmed report disables generation
  const unconfirmed = computeInterpretationUiState({
    report: {
      reportId: 'rep_1',
      confirmedByUser: false,
      processingStatus: 'needs_review',
      structuredValues: [{ itemId: '1', testName: 'Hemoglobin', value: 11.2 }]
    }
  });
  assert.equal(unconfirmed.mode, 'unconfirmed_blocked');
  assert.equal(unconfirmed.canGenerate, false);

  // Confirmed report without interpretations -> ready_to_generate
  const ready = computeInterpretationUiState({
    report: {
      reportId: 'rep_1',
      confirmedByUser: true,
      processingStatus: 'confirmed',
      structuredValues: [{ itemId: '1', testName: 'Hemoglobin', value: 11.2 }]
    }
  });
  assert.equal(ready.mode, 'ready_to_generate');
  assert.equal(ready.canGenerate, true);

  // Generating state prevents duplicate submit
  const generating = computeInterpretationUiState({
    report: { reportId: 'rep_1', confirmedByUser: true, processingStatus: 'confirmed', structuredValues: [{}] },
    generating: true
  });
  assert.equal(generating.mode, 'generating');
  assert.equal(generating.canGenerate, false);

  // Stale warning prioritized when lab values changed after interpretation
  const stale = computeInterpretationUiState({
    report: { reportId: 'rep_1', confirmedByUser: true, processingStatus: 'confirmed', structuredValues: [{}] },
    latestInterpretation: { overallStatus: 'supported_interpretation', isStale: true }
  });
  assert.equal(stale.mode, 'stale');
  assert.equal(stale.isStale, true);
  assert.equal(stale.showRegenerate, true);

  // Provider unavailable & validation failed & abstention states
  for (const [status, expectedMode] of [
    ['generation_unavailable', 'provider_unavailable'],
    ['validation_failed', 'validation_failed'],
    ['insufficient_evidence', 'insufficient_evidence'],
    ['limited_evidence', 'partial'],
    ['supported_interpretation', 'success']
  ]) {
    const res = computeInterpretationUiState({
      report: { reportId: 'rep_1', confirmedByUser: true, processingStatus: 'confirmed', structuredValues: [{}] },
      latestInterpretation: { overallStatus: status, isStale: false }
    });
    assert.equal(res.mode, expectedMode);
    assert.ok(OVERALL_STATUS_META[status]);
  }
});

test('Citation URL sanitizer accepts only safe http/https URLs', () => {
  assert.equal(
    sanitizeExternalCitationUrl('https://medlineplus.gov/lab-tests/hemoglobin-test/'),
    'https://medlineplus.gov/lab-tests/hemoglobin-test/'
  );
  assert.equal(sanitizeExternalCitationUrl('javascript:alert(1)'), null);
  assert.equal(sanitizeExternalCitationUrl('data:text/html,<script>'), null);
  assert.equal(sanitizeExternalCitationUrl(''), null);
});
