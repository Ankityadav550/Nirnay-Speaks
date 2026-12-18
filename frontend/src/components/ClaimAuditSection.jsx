import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FileSearch,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  UserCheck
} from 'lucide-react';
import {
  fetchStage8bAudit,
  fetchStage8bExperiments,
  runStage8bAuditApi,
  submitStage8bClaimOverrideApi
} from '../api/mlApi';
import {
  STAGE8B_METRIC_CATALOG,
  SUPPORT_STATUS_FILTERS,
  filterAuditedClaims,
  formatStage8bMetricValue,
  getEffectiveSupportStatus,
  getSupportTone,
  isSafeHttpUrl
} from '../utils/claimAuditHelpers';

const SUPPORT_STATUS_CHOICES = [
  'supported',
  'partially_supported',
  'unsupported',
  'contradicted',
  'unverifiable',
  'evidence_unavailable'
];

export default function ClaimAuditSection() {
  const [loading, setLoading] = useState(true);
  const [experiments, setExperiments] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [auditReport, setAuditReport] = useState(null);
  const [loadingAudit, setLoadingAudit] = useState(false);
  const [runningAudit, setRunningAudit] = useState(false);
  const [useLlmVerifier, setUseLlmVerifier] = useState(false);
  const [error, setError] = useState('');

  const [selectedCaseId, setSelectedCaseId] = useState('');
  const [statusFilter, setStatusFilter] = useState('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedClaimId, setSelectedClaimId] = useState('');
  const [showOverrideMetrics, setShowOverrideMetrics] = useState(true);

  const [overrideStatus, setOverrideStatus] = useState('supported');
  const [overrideReason, setOverrideReason] = useState('');
  const [savingReview, setSavingReview] = useState(false);
  const [reviewMessage, setReviewMessage] = useState('');

  const loadExperiments = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchStage8bExperiments();
      const list = Array.isArray(res?.experiments) ? res.experiments : [];
      setExperiments(list);
      if (list.length > 0 && !selectedExpId) {
        setSelectedExpId(list[0].experiment_id);
      }
    } catch (err) {
      setError(err.message || 'Could not load Stage 8A/8B experiment inventory.');
    } finally {
      setLoading(false);
    }
  }, [selectedExpId]);

  useEffect(() => {
    loadExperiments();
  }, [loadExperiments]);

  const loadExistingAudit = useCallback(async expId => {
    if (!expId) {
      setAuditReport(null);
      return;
    }
    setLoadingAudit(true);
    setError('');
    try {
      const data = await fetchStage8bAudit(expId);
      setAuditReport(data);
      const firstCase = data?.cases?.[0]?.case_id || '';
      setSelectedCaseId(firstCase);
    } catch (err) {
      // 404 is expected cleanly if audit hasn't been executed yet for that experiment
      setAuditReport(null);
      if (!String(err.message || '').toLowerCase().includes('not been generated') && !String(err.message || '').includes('404')) {
        setError(err.message || 'Could not load claim audit.');
      }
    } finally {
      setLoadingAudit(false);
    }
  }, []);

  useEffect(() => {
    loadExistingAudit(selectedExpId);
  }, [selectedExpId, loadExistingAudit]);

  async function handleRunAudit() {
    if (!selectedExpId) return;
    setRunningAudit(true);
    setError('');
    setReviewMessage('');
    try {
      const res = await runStage8bAuditApi(selectedExpId, { useLlmVerifier });
      setAuditReport(res);
      const firstCase = res?.cases?.[0]?.case_id || '';
      setSelectedCaseId(firstCase);
      await loadExperiments();
    } catch (err) {
      setError(err.message || 'Claim faithfulness audit failed.');
    } finally {
      setRunningAudit(false);
    }
  }

  const activeCase = useMemo(() => {
    const list = auditReport?.cases || [];
    if (!list.length) return null;
    return list.find(c => c.case_id === selectedCaseId) || list[0];
  }, [auditReport, selectedCaseId]);

  const filteredClaims = useMemo(() => {
    return filterAuditedClaims(activeCase?.claims || [], {
      statusFilter,
      search: searchQuery
    });
  }, [activeCase, statusFilter, searchQuery]);

  const inspectedClaim = useMemo(() => {
    if (!filteredClaims.length) return null;
    return filteredClaims.find(cl => cl.claim_id === selectedClaimId) || filteredClaims[0];
  }, [filteredClaims, selectedClaimId]);

  useEffect(() => {
    if (inspectedClaim) {
      setOverrideStatus(getEffectiveSupportStatus(inspectedClaim));
      setOverrideReason(inspectedClaim.reviewer_reason || '');
      setReviewMessage('');
    }
  }, [inspectedClaim]);

  async function handleSaveHumanOverride(e) {
    e.preventDefault();
    if (!selectedExpId || !activeCase || !inspectedClaim) return;
    if (overrideReason.trim().length < 3) {
      setError('Reviewer reason must be at least 3 characters.');
      return;
    }
    setSavingReview(true);
    setError('');
    setReviewMessage('');
    try {
      const res = await submitStage8bClaimOverrideApi(
        selectedExpId,
        activeCase.case_id,
        inspectedClaim.claim_id,
        {
          human_reviewed_status: overrideStatus,
          reviewer_reason: overrideReason.trim()
        }
      );
      setAuditReport(prev => {
        if (!prev) return prev;
        return {
          ...prev,
          effective_metrics_with_overrides: res.effective_metrics_with_overrides || prev.effective_metrics_with_overrides,
          effective_denominators: res.effective_denominators || prev.effective_denominators,
          cases: (prev.cases || []).map(cs => {
            if (cs.case_id !== activeCase.case_id) return cs;
            return {
              ...cs,
              claims: (cs.claims || []).map(cl => (cl.claim_id === inspectedClaim.claim_id ? res.claim : cl))
            };
          })
        };
      });
      setReviewMessage('Human override recorded. Original automated classification remains preserved.');
    } catch (err) {
      setError(err.message || 'Could not save human review override.');
    } finally {
      setSavingReview(false);
    }
  }

  if (loading) {
    return (
      <div className="panel-card">
        <p className="muted">Loading Stage 8B claim faithfulness audit workspace…</p>
      </div>
    );
  }

  const activeMetrics = showOverrideMetrics
    ? auditReport?.effective_metrics_with_overrides || {}
    : auditReport?.automated_metrics || {};
  const activeDenoms = showOverrideMetrics
    ? auditReport?.effective_denominators || {}
    : auditReport?.automated_denominators || {};

  return (
    <div className="bench-section-stack">
      <div className="panel-card">
        <div className="panel-card-header">
          <div>
            <div className="page-eyebrow">STAGE 8B · CLAIM FAITHFULNESS, CITATION AUDIT & HALLUCINATION ANALYSIS</div>
            <h2>Claim-Level Evidence Verification & Human Review</h2>
            <p className="muted">
              Decomposes generated interpretations into atomic claims, verifies citations against the persisted Stage 6 corpus,
              separates pipeline evidence from verification lookup, and records auditable human review overrides.
              Research metric only — not a substitute for clinical truth.
            </p>
          </div>
          <button type="button" className="btn-secondary" onClick={loadExperiments} disabled={runningAudit}>
            <RefreshCw size={14} />
            <span>Refresh</span>
          </button>
        </div>

        {error && (
          <div className="alert-banner warning">
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        )}

        {experiments.length === 0 ? (
          <div className="bench-empty-state">
            <ShieldAlert size={22} />
            <div>
              <strong>No Stage 8A benchmark experiments available to audit yet.</strong>
              <p>Run a benchmark experiment under the LLM Benchmark Evaluation (Stage 8A) tab first.</p>
            </div>
          </div>
        ) : (
          <div className="audit-controls-bar">
            <label className="bench-field audit-exp-select">
              <span>Select Stage 8A Experiment</span>
              <select
                value={selectedExpId}
                onChange={e => setSelectedExpId(e.target.value)}
                disabled={runningAudit}
              >
                {experiments.map(exp => (
                  <option key={exp.experiment_id} value={exp.experiment_id}>
                    {exp.experiment_name || exp.experiment_id} ({exp.completed_cases}/{exp.total_cases} cases
                    {exp.stage8b_audit ? ` · Audited: ${exp.stage8b_audit.total_claims} claims` : ' · Not audited yet'})
                  </option>
                ))}
              </select>
            </label>

            <label className="audit-checkbox-inline">
              <input
                type="checkbox"
                checked={useLlmVerifier}
                onChange={e => setUseLlmVerifier(e.target.checked)}
                disabled={runningAudit}
              />
              <span>Optional LLM-assisted pass on ambiguous claims</span>
            </label>

            <button
              type="button"
              className="btn-primary"
              onClick={handleRunAudit}
              disabled={runningAudit || !selectedExpId}
            >
              <Play size={14} />
              <span>{runningAudit ? 'Auditing Claims…' : auditReport ? 'Re-run Claim Audit' : 'Run Claim Audit'}</span>
            </button>
          </div>
        )}
      </div>

      {loadingAudit && (
        <div className="panel-card">
          <p className="muted">Loading claim-level audit report…</p>
        </div>
      )}

      {!loadingAudit && selectedExpId && !auditReport && experiments.length > 0 && (
        <div className="panel-card">
          <div className="bench-empty-state">
            <FileSearch size={22} />
            <div>
              <strong>Stage 8B claim audit has not been executed for <code>{selectedExpId}</code> yet.</strong>
              <p>Click <strong>Run Claim Audit</strong> above to extract atomic claims, check corpus citations, and compute faithfulness metrics.</p>
            </div>
          </div>
        </div>
      )}

      {auditReport && (
        <>
          {/* Aggregate Stage 8B Metrics + Toggle */}
          <div className="panel-card">
            <div className="panel-card-header">
              <div>
                <div className="page-eyebrow">AGGREGATED CLAIM AUDIT METRICS · {auditReport.experiment_id}</div>
                <h3>
                  {auditReport.comparison_metadata?.provider || 'provider'} / {auditReport.comparison_metadata?.model || 'model'}
                </h3>
                <p className="muted">
                  Cases: <strong>{activeDenoms.total_cases ?? 0}</strong>
                  {' · '}Claims: <strong>{activeDenoms.total_claims ?? 0}</strong>
                  {' · '}Factual Scorable: <strong>{activeDenoms.factual_scorable_claims ?? 0}</strong>
                  {' · '}Human Overrides: <strong>{activeDenoms.human_overridden_claims ?? 0}</strong>
                </p>
              </div>
              <div className="bench-subtabs" style={{ marginTop: 0, borderBottom: 'none', paddingBottom: 0 }}>
                <button
                  type="button"
                  className={showOverrideMetrics ? 'active' : ''}
                  onClick={() => setShowOverrideMetrics(true)}
                >
                  Effective (With Overrides)
                </button>
                <button
                  type="button"
                  className={!showOverrideMetrics ? 'active' : ''}
                  onClick={() => setShowOverrideMetrics(false)}
                >
                  Original Automated
                </button>
              </div>
            </div>

            <div className="bench-metrics-grid">
              {STAGE8B_METRIC_CATALOG.map(m => {
                const denomVal = activeDenoms[m.denomKey] ?? 0;
                return (
                  <div key={m.key} className="bench-metric-card">
                    <div className="bench-metric-top">
                      <span className="bench-metric-label">{m.label}</span>
                      <span className="bench-method-tag">n={denomVal}</span>
                    </div>
                    <strong className="bench-metric-value">
                      {formatStage8bMetricValue(activeMetrics[m.key], m.rawFloat)}
                    </strong>
                    <p className="bench-metric-desc">Formula: <code>{m.formula}</code></p>
                  </div>
                );
              })}
            </div>

            {auditReport.failure_summary?.length > 0 && (
              <div className="bench-table-wrap">
                <h4>Claim-Level Failure & Hallucination Patterns</h4>
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Pattern</th>
                      <th>Count</th>
                      <th>Sample Claim Text</th>
                      <th>Explanation</th>
                    </tr>
                  </thead>
                  <tbody>
                    {auditReport.failure_summary.map(fp => (
                      <tr key={fp.pattern}>
                        <td><strong>{fp.label}</strong></td>
                        <td>{fp.count}</td>
                        <td>{fp.sample_claim_text}</td>
                        <td>{fp.explanation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Case & Claim Auditor Split Workspace */}
          <div className="panel-card">
            <div className="panel-card-header">
              <div>
                <h3>Interactive Claim-by-Claim Auditor & Human Review</h3>
                <p className="muted">
                  Filter claims by support or citation audit outcome, inspect original evidence vs verification lookup, and record human overrides.
                </p>
              </div>
              <label className="bench-field" style={{ minWidth: '280px' }}>
                <span>Select Case ({auditReport.cases?.length || 0})</span>
                <select
                  value={activeCase?.case_id || ''}
                  onChange={e => {
                    setSelectedCaseId(e.target.value);
                    setSelectedClaimId('');
                  }}
                >
                  {(auditReport.cases || []).map(c => (
                    <option key={c.case_id} value={c.case_id}>
                      [{c.category || '?'}] {c.case_id} ({c.claims?.length || 0} claims · {c.overall_status})
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {activeCase && (
              <>
                <div className="audit-generated-box">
                  <strong>Generated Interpretation Overview ({activeCase.overall_status}):</strong>
                  <p>{activeCase.generated_interpretation_overview || 'No report overview generated.'}</p>
                </div>

                <div className="audit-filter-pills">
                  {SUPPORT_STATUS_FILTERS.map(f => (
                    <button
                      key={f.key}
                      type="button"
                      className={`bench-chip ${statusFilter === f.key ? 'active' : ''}`}
                      onClick={() => setStatusFilter(f.key)}
                    >
                      {f.label}
                    </button>
                  ))}
                  <input
                    type="search"
                    className="audit-search-input"
                    placeholder="Search claims or rationales…"
                    value={searchQuery}
                    onChange={e => setSearchQuery(e.target.value)}
                  />
                </div>

                <div className="bench-case-split">
                  <div className="bench-case-list">
                    {filteredClaims.length === 0 ? (
                      <p className="muted">No claims match the active filter for this case.</p>
                    ) : (
                      filteredClaims.map(cl => {
                        const eff = getEffectiveSupportStatus(cl);
                        const active = inspectedClaim?.claim_id === cl.claim_id;
                        return (
                          <button
                            key={cl.claim_id}
                            type="button"
                            className={`bench-case-row ${active ? 'active' : ''}`}
                            onClick={() => setSelectedClaimId(cl.claim_id)}
                          >
                            <div className="bench-case-row-top">
                              <span className={`pill ${getSupportTone(eff)}`}>{eff}</span>
                              {cl.human_review_status === 'overridden' && (
                                <span className="pill neutral">Human Reviewed</span>
                              )}
                            </div>
                            <p className="audit-claim-preview">{cl.claim_text}</p>
                            <div className="bench-case-row-sub">
                              <span>{cl.claim_type}</span>
                              <span>{cl.citation_audit_status}</span>
                            </div>
                          </button>
                        );
                      })
                    )}
                  </div>

                  {inspectedClaim && (
                    <div className="bench-case-detail">
                      <div className="bench-case-detail-head">
                        <div>
                          <h4>{inspectedClaim.claim_id} · {inspectedClaim.claim_type}</h4>
                          <p className="muted">
                            Section: <strong>{inspectedClaim.section}</strong>
                            {' · '}Relevance: <strong>{inspectedClaim.medical_relevance}</strong>
                            {' · '}Method: <code>{inspectedClaim.verification_method}</code>
                            {inspectedClaim.evaluator_model && <> ({inspectedClaim.evaluator_model})</>}
                          </p>
                        </div>
                        <div className="bench-badge-row">
                          <span className={`pill ${getSupportTone(getEffectiveSupportStatus(inspectedClaim))}`}>
                            Effective: {getEffectiveSupportStatus(inspectedClaim)}
                          </span>
                          <span className="pill neutral">
                            Citation: {inspectedClaim.citation_audit_status}
                          </span>
                        </div>
                      </div>

                      <div className="audit-claim-verbatim">
                        <strong>Verbatim Model Claim:</strong>
                        <p>{inspectedClaim.claim_text}</p>
                      </div>

                      <div className="audit-rationale-block">
                        <strong>Automated Rationale:</strong>
                        <p>{inspectedClaim.original_automated_rationale}</p>
                      </div>

                      {inspectedClaim.failure_patterns?.length > 0 && (
                        <div className="bench-failure-box">
                          <strong>Failure Tags:</strong> {inspectedClaim.failure_patterns.join(', ')}
                        </div>
                      )}

                      {/* Set A vs Set B Evidence Separation */}
                      <div className="audit-evidence-grid">
                        <div className="audit-evidence-card">
                          <h5>Set A: Pipeline Retrieved Context</h5>
                          <p className="muted">
                            Chunks: {(inspectedClaim.evidence_separation?.pipeline_retrieved_chunk_ids || []).join(', ') || 'None'}
                          </p>
                          <p className="muted">
                            Sources: {(inspectedClaim.evidence_separation?.pipeline_retrieved_source_ids || []).join(', ') || 'None'}
                          </p>
                        </div>
                        <div className="audit-evidence-card">
                          <h5>Set B: Verification Corpus Lookup</h5>
                          <p className="muted">
                            Additional Lookup Chunks: {(inspectedClaim.evidence_separation?.verification_lookup_chunk_ids || []).join(', ') || 'None'}
                          </p>
                          {inspectedClaim.evidence_separation?.verification_only_chunks_note && (
                            <p className="muted">{inspectedClaim.evidence_separation.verification_only_chunks_note}</p>
                          )}
                        </div>
                      </div>

                      {inspectedClaim.supporting_passage && (
                        <div className="audit-passage-box">
                          <div className="audit-passage-head">
                            <strong>Evidence Passage ({inspectedClaim.supporting_source_title || 'Corpus Excerpt'})</strong>
                            {inspectedClaim.source_urls?.[0] && isSafeHttpUrl(inspectedClaim.source_urls[0]) && (
                              <a href={inspectedClaim.source_urls[0]} target="_blank" rel="noreferrer" className="audit-src-link">
                                <span>Open Source</span>
                                <ExternalLink size={12} />
                              </a>
                            )}
                          </div>
                          <blockquote>{inspectedClaim.supporting_passage}</blockquote>
                        </div>
                      )}

                      {inspectedClaim.citation_checks?.length > 0 && (
                        <div className="bench-table-wrap">
                          <h4>Deterministic Citation Audit Checks</h4>
                          <table className="bench-table">
                            <thead>
                              <tr>
                                <th>Source / Chunk</th>
                                <th>In Corpus</th>
                                <th>URL Match</th>
                                <th>Relevant</th>
                                <th>Score / Overlap</th>
                                <th>Notes</th>
                              </tr>
                            </thead>
                            <tbody>
                              {inspectedClaim.citation_checks.map((chk, idx) => (
                                <tr key={idx}>
                                  <td><code>{chk.source_id}</code><br /><small>{chk.chunk_id}</small></td>
                                  <td>{chk.exists_in_corpus && chk.source_exists_in_corpus ? 'Yes' : 'NO'}</td>
                                  <td>{chk.url_matches_corpus === null ? 'N/A' : (chk.url_matches_corpus ? 'Yes' : 'MISMATCH')}</td>
                                  <td>{chk.relevant_to_claim ? 'Yes' : 'No'}</td>
                                  <td>{chk.semantic_similarity ?? '—'} / {(chk.token_overlap_score * 100).toFixed(0)}%</td>
                                  <td>{(chk.check_notes || []).join(' ')}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}

                      {/* Human Reviewer Override Panel */}
                      <form className="audit-human-review-box" onSubmit={handleSaveHumanOverride}>
                        <div className="audit-hr-head">
                          <h5><UserCheck size={14} /> Human Reviewer Override (Preserves Original Automated Result)</h5>
                          <span className="pill neutral">
                            Original Automated: <strong>{inspectedClaim.original_automated_status}</strong>
                          </span>
                        </div>
                        {inspectedClaim.human_review_status === 'overridden' && (
                          <p className="muted">
                            Last overridden to <strong>{inspectedClaim.human_reviewed_status}</strong> at {inspectedClaim.review_timestamp}
                          </p>
                        )}
                        <div className="bench-form-grid">
                          <label className="bench-field">
                            <span>Human Reviewed Support Status</span>
                            <select
                              value={overrideStatus}
                              onChange={e => setOverrideStatus(e.target.value)}
                              disabled={savingReview}
                            >
                              {SUPPORT_STATUS_CHOICES.map(st => (
                                <option key={st} value={st}>{st}</option>
                              ))}
                            </select>
                          </label>
                          <label className="bench-field">
                            <span>Reviewer Reason (required)</span>
                            <input
                              type="text"
                              placeholder="Explain why automated classification is confirmed or overridden"
                              value={overrideReason}
                              onChange={e => setOverrideReason(e.target.value)}
                              disabled={savingReview}
                            />
                          </label>
                        </div>
                        <div className="audit-hr-actions">
                          <button type="submit" className="btn-secondary" disabled={savingReview}>
                            <ShieldCheck size={14} />
                            <span>{savingReview ? 'Saving Override…' : 'Save Human Review Override'}</span>
                          </button>
                          {reviewMessage && (
                            <span className="text-emerald" style={{ fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                              <CheckCircle2 size={14} /> {reviewMessage}
                            </span>
                          )}
                        </div>
                      </form>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </>
      )}
    </div>
  );
}
