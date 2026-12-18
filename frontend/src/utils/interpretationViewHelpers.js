export const OVERALL_STATUS_META = {
  supported_interpretation: {
    label: 'Supported Interpretation',
    tone: 'ready',
    description: 'Confirmed laboratory findings were explained with verified medical references.'
  },
  limited_evidence: {
    label: 'Partial / Limited Evidence',
    tone: 'backend-ready',
    description: 'Some findings were interpreted with citations while others abstained due to missing data or weak evidence.'
  },
  insufficient_evidence: {
    label: 'Insufficient Evidence (Abstained)',
    tone: 'warn-chip',
    description: 'No confirmed findings had both complete input metadata and relevant curated evidence.'
  },
  generation_unavailable: {
    label: 'AI Generation Unavailable',
    tone: 'warn-chip',
    description: 'LLM provider credentials or runtime are unavailable. Rule-based comparisons and retrieved evidence remain visible.'
  },
  validation_failed: {
    label: 'Validation Failed (Withheld)',
    tone: 'danger-chip',
    description: 'Model output failed schema or citation verification and was safely withheld.'
  },
  failed: {
    label: 'Generation Error',
    tone: 'danger-chip',
    description: 'Interpretation service encountered an error.'
  }
};

export const RANGE_CATEGORY_META = {
  below_range: { label: 'Below Reported Range', cls: 'warn-chip' },
  above_range: { label: 'Above Reported Range', cls: 'warn-chip' },
  within_range: { label: 'Within Reported Range', cls: 'ready' },
  unable_to_determine: { label: 'Unable to Determine', cls: 'neutral-chip' }
};

export function sanitizeExternalCitationUrl(rawUrl) {
  try {
    const parsed = new URL(String(rawUrl || '').trim());
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

export function computeInterpretationUiState({
  report,
  loading = false,
  generating = false,
  deleting = false,
  latestInterpretation = null,
  error = ''
}) {
  const isConfirmed = Boolean(
    report && (report.confirmedByUser || report.processingStatus === 'confirmed')
  );
  const hasValues = Boolean(report && Array.isArray(report.structuredValues) && report.structuredValues.length > 0);
  const canGenerate = Boolean(report && isConfirmed && hasValues && !generating && !loading && !deleting);

  let mode = 'empty';
  if (loading) mode = 'loading';
  else if (generating) mode = 'generating';
  else if (!isConfirmed || !hasValues) mode = 'unconfirmed_blocked';
  else if (error && !latestInterpretation) mode = 'error';
  else if (!latestInterpretation) mode = 'ready_to_generate';
  else if (latestInterpretation.isStale) mode = 'stale';
  else if (latestInterpretation.overallStatus === 'generation_unavailable') mode = 'provider_unavailable';
  else if (latestInterpretation.overallStatus === 'validation_failed') mode = 'validation_failed';
  else if (latestInterpretation.overallStatus === 'insufficient_evidence') mode = 'insufficient_evidence';
  else if (latestInterpretation.overallStatus === 'limited_evidence') mode = 'partial';
  else if (latestInterpretation.overallStatus === 'supported_interpretation') mode = 'success';
  else mode = 'error';

  return {
    mode,
    isConfirmed,
    hasValues,
    canGenerate,
    isStale: Boolean(latestInterpretation?.isStale),
    showRegenerate: Boolean(latestInterpretation && isConfirmed && hasValues)
  };
}
