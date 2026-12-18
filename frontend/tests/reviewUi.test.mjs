import test from 'node:test';
import assert from 'node:assert/strict';

const {
  formatStructuredReviewReasons,
  getRowIndicatorState,
  summarizeAmbiguousFragments,
  buildRowFromAmbiguousFragment,
  applyCellEdit
} = await import('../src/utils/reviewViewHelpers.js');

test('Review helpers format structured reasons and row indicators cleanly', () => {
  const row = {
    itemId: 'r1',
    testName: 'Mean Corpuscular Hemoglobin Concentration',
    value: '33.2',
    unit: '',
    referenceRange: '',
    reviewStatus: 'needs_review',
    reviewReasonDetails: [
      { code: 'missing_unit', label: 'Unit missing', explanation: 'Unit not detected' },
      { code: 'missing_reference_range', label: 'Reference range missing', explanation: 'Range not detected' },
      { code: 'missing_unit', label: 'Unit missing', explanation: 'Duplicate code deduped' }
    ]
  };
  const formatted = formatStructuredReviewReasons(row);
  assert.equal(formatted.length, 2);
  assert.equal(formatted[0].label, 'Unit missing');

  const indicator = getRowIndicatorState(row);
  assert.equal(indicator.key, 'missing_field');
  assert.equal(indicator.tone, 'needs_review');

  const misaligned = getRowIndicatorState({
    reviewStatus: 'needs_review',
    reviewReasonDetails: [{ code: 'possible_column_misalignment', label: 'Possible OCR column misalignment' }]
  });
  assert.equal(misaligned.key, 'ambiguous_row');
  assert.equal(misaligned.label, 'Ambiguous row');
});

test('Ambiguous fragment summarization and manual row addition preserve edits safely', () => {
  const summary = summarizeAmbiguousFragments([
    { pageNumber: 1, text: 'High 40 %', reasonCode: 'possible_flag_as_test_name', classification: 'ambiguous', suggestedRow: { value: 40, unit: '%', reportedFlag: 'High' } },
    { pageNumber: 1, text: 'Dept 4', reasonCode: 'possible_metadata', classification: 'possible_metadata' }
  ]);
  assert.equal(summary.total, 2);
  assert.equal(summary.ambiguousLab.length, 1);
  assert.equal(summary.possibleMetadata.length, 1);

  const baseRows = [
    { itemId: 'row1', testName: 'Hemoglobin', value: '13.5', unit: 'g/dL', originalValueText: '13.2', userEdited: true }
  ];
  const editedRows = applyCellEdit(baseRows, 0, 'unit', 'g/dL');
  assert.equal(editedRows[0].originalValueText, '13.2');
  assert.equal(editedRows[0].userEdited, true);

  const added = buildRowFromAmbiguousFragment(summary.ambiguousLab[0], editedRows.length);
  const combined = [...editedRows, added];
  assert.equal(combined.length, 2);
  assert.equal(combined[0].value, '13.5'); // Existing edited row preserved!
  assert.equal(combined[1].value, '40');
  assert.equal(combined[1].unit, '%');
  assert.equal(combined[1].reportedFlag, 'High');
  assert.equal(combined[1].userAdded, true);
});
