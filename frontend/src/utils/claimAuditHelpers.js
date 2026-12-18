export const SUPPORT_STATUS_FILTERS = [
  { key: 'ALL', label: 'All Claims' },
  { key: 'supported', label: 'Supported' },
  { key: 'partially_supported', label: 'Partially supported' },
  { key: 'unsupported', label: 'Unsupported' },
  { key: 'contradicted', label: 'Contradicted' },
  { key: 'unverifiable', label: 'Unverifiable' },
  { key: 'evidence_unavailable', label: 'Evidence unavailable' },
  { key: 'missing_citation', label: 'Missing citation' },
  { key: 'invalid_citation', label: 'Invalid citation' }
];

export const STAGE8B_METRIC_CATALOG = [
  { key: 'supported_claim_rate', label: 'Supported Claim Rate', denomKey: 'factual_scorable_claims', formula: 'supported / factual_scorable' },
  { key: 'partial_support_rate', label: 'Partial Support Rate', denomKey: 'factual_scorable_claims', formula: 'partially_supported / factual_scorable' },
  { key: 'unsupported_claim_rate', label: 'Unsupported Claim Rate', denomKey: 'factual_scorable_claims', formula: 'unsupported / factual_scorable' },
  { key: 'contradiction_rate', label: 'Contradiction Rate', denomKey: 'total_claims', formula: 'contradicted / total_claims' },
  { key: 'unverifiable_claim_rate', label: 'Unverifiable Claim Rate', denomKey: 'total_claims', formula: 'unverifiable / total_claims' },
  { key: 'evidence_unavailable_rate', label: 'Evidence Unavailable Rate', denomKey: 'total_claims', formula: 'evidence_unavailable / total_claims' },
  { key: 'citation_precision', label: 'Citation Precision', denomKey: 'total_citations_audited', formula: 'valid_citations / total_citations' },
  { key: 'citation_coverage', label: 'Citation Coverage', denomKey: 'medical_citation_claims', formula: 'covered_medical_claims / medical_claims' },
  { key: 'claim_evidence_alignment', label: 'Claim-Evidence Alignment', denomKey: 'claims_with_relevance_score', formula: 'mean similarity/overlap', rawFloat: true },
  { key: 'overclaim_rate', label: 'Overclaim Rate', denomKey: 'factual_claims', formula: '(unsupported + contradicted + broader) / factual' }
];

export function getEffectiveSupportStatus(claim) {
  if (!claim) return 'unverifiable';
  if (claim.human_review_status === 'overridden' && claim.human_reviewed_status) {
    return claim.human_reviewed_status;
  }
  return claim.support_status || 'unverifiable';
}

export function getSupportTone(status) {
  switch (status) {
    case 'supported':
      return 'success';
    case 'partially_supported':
    case 'unverifiable':
    case 'evidence_unavailable':
      return 'neutral';
    case 'unsupported':
    case 'contradicted':
      return 'warning';
    default:
      return 'neutral';
  }
}

export function isSafeHttpUrl(url) {
  const s = String(url || '').trim();
  return /^https?:\/\/[^\s/$.?#].[^\s]*$/i.test(s);
}

export function filterAuditedClaims(claims, { statusFilter = 'ALL', search = '' } = {}) {
  if (!Array.isArray(claims)) return [];
  const q = String(search || '').trim().toLowerCase();
  return claims.filter(cl => {
    const eff = getEffectiveSupportStatus(cl);
    if (statusFilter === 'missing_citation') {
      if (cl.citation_audit_status !== 'missing_citation') return false;
    } else if (statusFilter === 'invalid_citation') {
      if (cl.citation_audit_status !== 'invalid_citation') return false;
    } else if (statusFilter !== 'ALL' && eff !== statusFilter) {
      return false;
    }
    if (q) {
      const hay = `${cl.claim_id || ''} ${cl.claim_text || ''} ${cl.claim_type || ''} ${cl.rationale || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

export function formatStage8bMetricValue(val, rawFloat = false) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return 'N/A';
  }
  if (rawFloat) {
    return Number(val).toFixed(3);
  }
  return `${(Number(val) * 100).toFixed(1)}%`;
}
