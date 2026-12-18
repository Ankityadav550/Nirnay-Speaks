export const REASON_CODE_LABELS = {
  missing_test_name: 'Test name missing',
  unknown_test_name: 'Unrecognized test name',
  missing_result: 'Result missing',
  missing_unit: 'Unit missing',
  missing_reference_range: 'Reference range missing',
  ambiguous_row: 'Ambiguous row',
  possible_flag_as_test_name: 'Flag in test name',
  possible_metadata: 'Possible metadata',
  possible_column_misalignment: 'Possible OCR column misalignment',
  invalid_reference_range: 'Invalid reference range',
  suspicious_value_unit_pair: 'Suspicious value/unit pair',
  low_ocr_confidence: 'Low extraction confidence',
  symbolic_result_requires_review: 'Symbolic / qualitative result',
  duplicate_row: 'Duplicate row',
  manual_entry: 'Manual entry'
};

export function formatStructuredReviewReasons(row) {
  if (!row) return [];
  const details = Array.isArray(row.reviewReasonDetails) ? row.reviewReasonDetails : [];
  if (details.length > 0) {
    const seen = new Set();
    return details
      .map(d => ({
        code: d.code || 'ambiguous_row',
        label: d.label || REASON_CODE_LABELS[d.code] || 'Needs review',
        explanation: d.explanation || d.label || 'Review required'
      }))
      .filter(d => {
        if (seen.has(d.code)) return false;
        seen.add(d.code);
        return true;
      });
  }
  const plain = Array.isArray(row.reviewReasons) ? row.reviewReasons : [];
  return plain.map((msg, i) => ({
    code: `reason_${i}`,
    label: msg,
    explanation: msg
  }));
}

export function getRowIndicatorState(row) {
  if (!row) return { key: 'needs_review', label: 'Needs review', tone: 'needs_review' };
  const reasons = formatStructuredReviewReasons(row);
  const codes = new Set(reasons.map(r => r.code));

  if (row.reviewStatus === 'confirmed' && !row.userEdited) {
    return { key: 'confirmed', label: 'Confirmed', tone: 'confirmed' };
  }
  if (row.userAdded || row.extractionMethod === 'manual_user_entry') {
    return {
      key: 'manual_entry',
      label: row.value === '' || !row.testName ? 'Manual (incomplete)' : 'Manual entry',
      tone: row.reviewStatus === 'needs_review' ? 'needs_review' : 'extracted'
    };
  }
  if (row.userEdited) {
    return {
      key: 'edited',
      label: row.reviewStatus === 'needs_review' ? 'Edited · needs review' : 'User edited',
      tone: row.reviewStatus === 'needs_review' ? 'needs_review' : 'extracted'
    };
  }
  if (codes.has('possible_metadata')) {
    return { key: 'possible_metadata', label: 'Possible metadata', tone: 'needs_review' };
  }
  if (codes.has('possible_flag_as_test_name') || codes.has('possible_column_misalignment') || codes.has('ambiguous_row')) {
    return { key: 'ambiguous_row', label: 'Ambiguous row', tone: 'needs_review' };
  }
  if (codes.has('missing_unit') || codes.has('missing_reference_range') || codes.has('missing_result') || codes.has('missing_test_name')) {
    return { key: 'missing_field', label: 'Missing field', tone: 'needs_review' };
  }
  if (row.reviewStatus === 'needs_review') {
    return { key: 'needs_review', label: 'Needs review', tone: 'needs_review' };
  }
  return { key: 'extracted', label: 'Ready to confirm', tone: 'extracted' };
}

export function summarizeAmbiguousFragments(ambiguousLines = []) {
  const list = Array.isArray(ambiguousLines) ? ambiguousLines : [];
  const possibleMetadata = [];
  const ambiguousLab = [];

  for (const item of list) {
    if (item?.classification === 'possible_metadata' || item?.reasonCode === 'possible_metadata') {
      possibleMetadata.push(item);
    } else {
      ambiguousLab.push(item);
    }
  }
  return {
    total: list.length,
    ambiguousLab,
    possibleMetadata
  };
}

export function buildRowFromAmbiguousFragment(fragment, existingCount = 0) {
  const sug = fragment?.suggestedRow || null;
  return {
    itemId: `lab_usr_${Date.now()}_${existingCount}`,
    testName: sug?.testName || '',
    normalizedTestName: null,
    originalTestName: sug?.originalTestName || '',
    value: sug?.value !== null && sug?.value !== undefined ? String(sug.value) : '',
    originalValueText: sug?.originalValueText || '',
    unit: sug?.unit || '',
    originalUnit: null,
    referenceRange: sug?.referenceRange || '',
    originalReferenceRange: null,
    reportedFlag: sug?.reportedFlag || '',
    confidence: null,
    confidenceLevel: 'manual',
    sourceSnippet: fragment?.text || '',
    pageNumber: fragment?.pageNumber || 1,
    extractionMethod: 'manual_user_entry',
    reviewStatus: 'needs_review',
    reviewReasons: ['Added manually from ambiguous fragment; verify fields.'],
    reviewReasonDetails: [
      {
        code: 'manual_entry',
        label: 'Added from fragment',
        explanation: 'Added manually from flagged fragment; verify test name, value, unit, and range.'
      }
    ],
    userEdited: true,
    userAdded: true
  };
}

export function applyCellEdit(rows, idx, field, val) {
  return rows.map((row, i) => (i === idx ? { ...row, [field]: val, userEdited: true } : row));
}
