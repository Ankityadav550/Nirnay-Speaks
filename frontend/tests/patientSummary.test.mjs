import test from 'node:test';
import assert from 'node:assert/strict';

const { buildPatientSummary, normalizeRowStatus } = await import('../src/utils/patientSummary.js');

test('patient summary is report-specific and distinguishes high, low, and normal values', () => {
  const report = {
    structuredValues: [
      { itemId: '1', testName: 'Hemoglobin', value: 9.8, unit: 'g/dL', referenceLow: 12, referenceHigh: 16, referenceRange: '12-16' },
      { itemId: '2', testName: 'Platelets', value: 280, unit: '10^3/uL', referenceLow: 150, referenceHigh: 400, referenceRange: '150-400' },
      { itemId: '3', testName: 'Glucose', value: 130, unit: 'mg/dL', referenceLow: 70, referenceHigh: 99, referenceRange: '70-99' }
    ]
  };

  const summary = buildPatientSummary(report);
  assert.equal(summary.overview.join(' ').includes('9.8 g/dL'), true);
  assert.equal(summary.attention.length, 2);
  assert.equal(summary.reassuring.length, 1);
  assert.equal(summary.details.length, 3);
});

test('patient summary does not fabricate values for empty reports', () => {
  const summary = buildPatientSummary({ structuredValues: [] });
  assert.equal(summary.overview[0].includes('No confirmed laboratory values'), true);
  assert.equal(summary.attention.length, 0);
  assert.equal(summary.details.length, 0);
});

test('row status follows corrected numeric values and reference bounds', () => {
  assert.equal(normalizeRowStatus({ value: 11, referenceLow: 12, referenceHigh: 16 }), 'low');
  assert.equal(normalizeRowStatus({ value: 17, referenceLow: 12, referenceHigh: 16 }), 'high');
  assert.equal(normalizeRowStatus({ value: 14, referenceLow: 12, referenceHigh: 16 }), 'normal');
  assert.equal(normalizeRowStatus({ value: 14, reportedFlag: 'H' }), 'high');
});
