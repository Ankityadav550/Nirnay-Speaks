import React, { useCallback, useEffect, useState } from 'react';
import {
  Sparkles,
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  ExternalLink,
  RefreshCw,
  BookOpenCheck,
  HelpCircle,
  Clock,
  ChevronDown,
  ChevronUp,
  Trash2,
  RotateCw
} from 'lucide-react';
import {
  deleteReportInterpretation,
  fetchInterpretationProviderStatus,
  fetchReportInterpretations,
  generateReportInterpretation,
  testInterpretationProviderConnection
} from '../api/reportsApi';
import {
  OVERALL_STATUS_META,
  RANGE_CATEGORY_META,
  computeInterpretationUiState,
  sanitizeExternalCitationUrl
} from '../utils/interpretationViewHelpers';
import { formatAppDate } from '../utils/settingsStore';
import AskNirnayChat from './AskNirnayChat';

export default function LabInterpretationPanel({
  report,
  dateFormat = 'locale_short',
  onReturnToReview,
  onInterpretationUpdated
}) {
  const [providerStatus, setProviderStatus] = useState(null);
  const [interpretations, setInterpretations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [testingConn, setTestingConn] = useState(false);
  const [connFeedback, setConnFeedback] = useState(null);
  const [error, setError] = useState('');
  const [expandedEvidenceIds, setExpandedEvidenceIds] = useState({});
  const [showDetailedReport, setShowDetailedReport] = useState(false);

  const loadData = useCallback(async () => {
    if (!report?.reportId) return;
    setLoading(true);
    setError('');
    try {
      const [prov, hist] = await Promise.all([
        fetchInterpretationProviderStatus().catch(() => null),
        fetchReportInterpretations(report.reportId)
      ]);
      if (prov) setProviderStatus(prov);
      setInterpretations(hist?.interpretations || []);
    } catch (err) {
      setError(err.message || 'Unable to load saved interpretations.');
    } finally {
      setLoading(false);
    }
  }, [report?.reportId, report?.updatedAt, report?.confirmedByUser, report?.processingStatus]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  useEffect(() => {
    setShowDetailedReport(false);
  }, [report?.reportId]);

  if (!report) return null;

  const latest = interpretations[0] || null;
  const uiState = computeInterpretationUiState({
    report,
    loading,
    generating,
    deleting: Boolean(deletingId),
    latestInterpretation: latest,
    error
  });

  async function handleGenerate() {
    if (!uiState.canGenerate) return;
    setGenerating(true);
    setError('');
    try {
      const res = await generateReportInterpretation(report.reportId);
      if (res?.interpretation) {
        setInterpretations(prev => [res.interpretation, ...prev.filter(i => i.interpretationId !== res.interpretation.interpretationId)]);
        onInterpretationUpdated?.(res.interpretation);
      } else {
        await loadData();
      }
    } catch (err) {
      setError(err.message || 'Could not generate evidence-grounded interpretation.');
    } finally {
      setGenerating(false);
    }
  }

  async function handleDeleteInterpretation(interpretationId) {
    setDeletingId(interpretationId);
    setError('');
    try {
      await deleteReportInterpretation(report.reportId, interpretationId);
      setInterpretations(prev => prev.filter(i => i.interpretationId !== interpretationId));
    } catch (err) {
      setError(err.message || 'Could not delete interpretation record.');
    } finally {
      setDeletingId(null);
    }
  }

  function toggleEvidence(itemId) {
    setExpandedEvidenceIds(prev => ({ ...prev, [itemId]: !prev[itemId] }));
  }

  async function handleTestConnection() {
    setTestingConn(true);
    setConnFeedback(null);
    try {
      const res = await testInterpretationProviderConnection();
      setConnFeedback(res);
      const fresh = await fetchInterpretationProviderStatus().catch(() => null);
      if (fresh) setProviderStatus(fresh);
    } catch (err) {
      setConnFeedback({
        success: false,
        connectionStatus: 'connection_failed',
        message: err.message || 'Provider connection test failed.'
      });
    } finally {
      setTestingConn(false);
    }
  }

  const statusMeta = latest
    ? (OVERALL_STATUS_META[latest.overallStatus] || OVERALL_STATUS_META.failed)
    : null;

  return (
    <div className="interp-panel-wrap">
      <div className="patient-chat-page-header">
        <div>
          <div className="page-eyebrow">NIRNAY SPEAK</div>
          <h2>Understand your laboratory report in simple words.</h2>
          <p>Report: <strong>{report.originalFilename}</strong></p>
        </div>
      </div>

      <div id={`ask-nirnay-${report.reportId}`}>
        <AskNirnayChat
          report={report}
          dateFormat={dateFormat}
          onViewDetailed={() => setShowDetailedReport(true)}
        />
      </div>

      {showDetailedReport && (
        <section className="detailed-report-view" aria-label="Detailed report">
          <div className="detailed-report-header">
            <div>
              <div className="page-eyebrow">DETAILED REPORT</div>
              <h3>Complete laboratory analysis</h3>
            </div>
            <button type="button" className="btn-secondary" onClick={() => setShowDetailedReport(false)}>
              Back to chat
            </button>
          </div>
          <div className="detailed-lab-table">
            {(report.structuredValues || []).map(row => {
              let status = 'Unknown';
              if (row.referenceLow != null && row.value != null && row.value < row.referenceLow) status = 'Low';
              else if (row.referenceHigh != null && row.value != null && row.value > row.referenceHigh) status = 'High';
              else if ((row.referenceLow != null || row.referenceHigh != null) && row.value != null) status = 'Normal';
              return (
                <div className="patient-detail-row" key={row.itemId}>
                  <strong>{row.testName}</strong>
                  <span>{row.value ?? 'Not provided'} {row.unit || ''}</span>
                  <span>{row.referenceRange || 'Not reported'}</span>
                  <span className={`status-chip ${status === 'Low' || status === 'High' ? 'warn-chip' : status === 'Normal' ? 'ready' : 'upcoming'}`}>{status}</span>
                </div>
              );
            })}
          </div>

      {/* Confirmation Gate Warning */}
      {!uiState.isConfirmed && (
        <div className="error-banner" role="alert" style={{ marginTop: 12 }}>
          <div className="error-banner-left">
            <Clock size={17} />
            <div>
              <strong>Human Confirmation Required</strong>
              <p>
                {uiState.hasValues
                  ? 'Interpretation is locked until you review the extracted laboratory table above and click "Confirm Extraction".'
                  : 'Extract or enter laboratory values and confirm the table before generating an interpretation.'}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Stale Interpretation Banner */}
      {uiState.isStale && (
        <div className="interp-stale-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={17} />
            <div>
              <strong>Stale Interpretation Warning</strong>
              <p>{latest.staleReason || 'Confirmed laboratory values changed after this interpretation was generated.'}</p>
            </div>
          </div>
          <button type="button" className="btn-secondary" onClick={handleGenerate} disabled={!uiState.canGenerate}>
            <RefreshCw size={14} />
            <span>Regenerate Now</span>
          </button>
        </div>
      )}

      {/* Error State */}
      {error && (
        <div className="error-banner" role="alert" style={{ marginTop: 12 }}>
          <div className="error-banner-left">
            <AlertTriangle size={17} />
            <div>
              <strong>Interpretation Request Error</strong>
              <p>{error}</p>
            </div>
          </div>
        </div>
      )}

      {/* Loading / Generating State */}
      {(loading || generating) && (
        <div className="loading-panel" style={{ marginTop: 12 }}>
          <div className="spinner" />
          <span>
            {generating
              ? 'Validating confirmed inputs, retrieving Stage 6 medical passages, and checking citations…'
              : 'Loading saved interpretations…'}
          </span>
        </div>
      )}

      {/* Empty Ready State */}
      {!loading && !generating && uiState.mode === 'ready_to_generate' && (
        <div className="empty-eval-card" style={{ marginTop: 12 }}>
          <Sparkles size={26} />
          <h3>Ready for Evidence-Grounded Interpretation</h3>
          <p>
            Confirmed values are locked in. Click <strong>Generate Interpretation</strong> to run range checks, retrieve Stage 6 references, and verify grounded explanations.
            {providerStatus && !providerStatus.available && (
              <span>
                {' '}Note: No external LLM key/Ollama runtime is currently active (<code>{providerStatus.provider}</code>), so running now will preserve rule-based comparisons and retrieved medical evidence with an explicit unavailable notice.
              </span>
            )}
          </p>
        </div>
      )}

      {/* Latest Interpretation Display */}
      {!loading && latest && (
        <div className="interp-result-wrap">

          {/* Validation Failure Notice */}
          {latest.overallStatus === 'validation_failed' && (
            <div className="error-banner" role="alert" style={{ marginTop: 12 }}>
              <div className="error-banner-left">
                <ShieldAlert size={17} />
                <div>
                  <strong>Output Withheld After Validation Failure</strong>
                  <p>{latest.reportSummary?.overview}</p>
                </div>
              </div>
            </div>
          )}

          {/* Section 1: Your Report Summary (Plain-Language First) */}
          <div className="interp-summary-card">
            <div className="panel-head-row">
              <div>
                <div className="page-eyebrow">1. YOUR REPORT SUMMARY</div>
                <h4>Plain-Language Overview of Your Uploaded Report</h4>
              </div>
            </div>
            <p className="interp-summary-overview">{latest.reportSummary?.overview}</p>
            {latest.reportSummary?.plain_language_summary &&
              latest.reportSummary.plain_language_summary !== latest.reportSummary?.overview && (
                <p className="muted" style={{ marginTop: 8 }}>
                  <strong>In plain words:</strong> {latest.reportSummary.plain_language_summary}
                </p>
              )}

            {/* Section 2 & 3: Findings That Need Attention vs Within Range */}
            <div className="audit-evidence-grid" style={{ marginTop: 12 }}>
              <div className="audit-evidence-card">
                <h5>2. Results That May Need Attention</h5>
                {latest.reportSummary?.results_needing_attention?.length > 0 ? (
                  <ul className="interp-bullets">
                    {latest.reportSummary.results_needing_attention.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted">No confirmed results exceeded the report&apos;s supplied reference bounds.</p>
                )}
              </div>

              <div className="audit-evidence-card">
                <h5>3. Results Within Reported Ranges</h5>
                {latest.reportSummary?.results_within_range?.length > 0 ? (
                  <ul className="interp-bullets">
                    {latest.reportSummary.results_within_range.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="muted">No findings with complete reference bounds fell inside normal intervals.</p>
                )}
              </div>
            </div>

            {/* Section 5: Overall Pattern (Tentative Only) */}
            {latest.reportSummary?.overall_pattern && (
              <div className="interp-limitations-note" style={{ marginTop: 10 }}>
                <strong>5. Overall Pattern (Tentative):</strong> {latest.reportSummary.overall_pattern}
              </div>
            )}

            {/* Section 6: What These Results Do Not Tell Us */}
            {latest.reportSummary?.limitations?.length > 0 && (
              <div className="interp-limitations-note" style={{ marginTop: 10 }}>
                <strong>6. What These Results Do Not Tell Us:</strong> {latest.reportSummary.limitations.join(' ')}
              </div>
            )}

            {/* Section 7: Questions to Discuss With Your Doctor */}
            {latest.reportSummary?.questions_for_doctor?.length > 0 && (
              <div className="audit-evidence-card" style={{ marginTop: 10 }}>
                <h5>7. Questions to Discuss With Your Doctor</h5>
                <ul className="interp-bullets">
                  {latest.reportSummary.questions_for_doctor.map((q, idx) => (
                    <li key={idx}>{q}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Section 4 & 8: Understand Your Tests (Abnormal Findings Prioritized First) + Sources */}
          <div className="section-header" style={{ marginTop: 14, marginBottom: 4 }}>
            <div>
              <div className="page-eyebrow">4. UNDERSTAND YOUR TESTS &amp; 8. VERIFIED SOURCES</div>
              <h4>Test-by-Test Breakdown</h4>
            </div>
          </div>
          <div className="interp-findings-grid">
            {[...(latest.findings || [])]
              .sort((a, b) => {
                const prio = f => (f.report_status === 'high' || f.report_status === 'low' ? 0 : f.report_status === 'unknown' ? 1 : 2);
                return prio(a) - prio(b);
              })
              .map(f => {
              const rangeMeta = RANGE_CATEGORY_META[f.range_category] || RANGE_CATEGORY_META.unable_to_determine;
              const isExpanded = expandedEvidenceIds[f.item_id] ?? true;
              const isInterpreted = f.interpretation_status === 'interpreted';
              return (
                <article key={f.item_id} className="interp-finding-card">
                  <div className="interp-finding-head">
                    <div>
                      <h4>{f.lab_test}</h4>
                      <div className="interp-value-line">
                        <span>
                          <strong>Reported Value:</strong> {f.reported_value || 'missing'} {f.reported_unit || ''}
                        </span>
                        <span>
                          <strong>Reference Range:</strong> {f.reference_range || 'Not reported'}
                        </span>
                        {f.reported_flag && (
                          <span><strong>Report Flag:</strong> {f.reported_flag}</span>
                        )}
                      </div>
                    </div>
                    <div className="source-badges">
                      <span className={`status-chip ${rangeMeta.cls}`}>{rangeMeta.label}</span>
                      <span
                        className={`status-chip ${
                          isInterpreted
                            ? 'ready'
                            : f.interpretation_status === 'validation_failed'
                              ? 'danger-chip'
                              : 'warn-chip'
                        }`}
                      >
                        {f.interpretation_status.replace(/_/g, ' ')}
                      </span>
                    </div>
                  </div>

                  <div className="interp-finding-body">
                    {f.plain_language_meaning && (
                      <div className="interp-section-block">
                        <h5><HelpCircle size={14} /> In Everyday Language</h5>
                        <p>{f.plain_language_meaning}</p>
                      </div>
                    )}

                    <div className="interp-section-block">
                      <h5><ShieldCheck size={14} /> What Your Report Shows &amp; Medical Meaning</h5>
                      <p>{f.summary}</p>
                      {f.why_test_is_useful && (
                        <p className="muted" style={{ marginTop: 4 }}>{f.why_test_is_useful}</p>
                      )}
                    </div>

                    {f.possible_significance?.length > 0 && (
                      <div className="interp-section-block">
                        <h5><BookOpenCheck size={14} /> Evidence-Supported Educational Possibilities</h5>
                        <ul className="interp-bullets">
                          {f.possible_significance.map((pt, i) => <li key={i}>{pt}</li>)}
                        </ul>
                      </div>
                    )}

                    {f.what_this_does_not_mean?.length > 0 && (
                      <div className="interp-section-block">
                        <h5><ShieldAlert size={14} /> What This Does Not Tell Us</h5>
                        <ul className="interp-bullets">
                          {f.what_this_does_not_mean.map((pt, i) => <li key={i}>{pt}</li>)}
                        </ul>
                      </div>
                    )}

                    <div className="interp-section-block">
                      <h5><HelpCircle size={14} /> Uncertainty &amp; Clinical Context Needed</h5>
                      <p>{f.uncertainty_explanation}</p>
                      {f.context_needed?.length > 0 && (
                        <p className="interp-context-line">
                          <strong>Helpful context for clinician discussion:</strong> {f.context_needed.join('; ')}
                        </p>
                      )}
                    </div>

                    <div className="interp-evidence-section">
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => toggleEvidence(f.item_id)}
                      >
                        <BookOpenCheck size={14} />
                        <span>Evidence Sources ({f.evidence?.length || 0})</span>
                        {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                      </button>

                      {isExpanded && (
                        f.evidence?.length > 0 ? (
                          <div className="interp-citations-list">
                            {f.evidence.map((ev, idx) => {
                              const safeUrl = sanitizeExternalCitationUrl(ev.source_url);
                              return (
                                <div key={`${ev.chunk_id}_${idx}`} className="interp-citation-card">
                                  <div className="interp-citation-head">
                                    <strong>{ev.source_title}</strong>
                                    {safeUrl && (
                                      <a
                                        href={safeUrl}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="rag-source-link"
                                      >
                                        <ExternalLink size={12} /> Open Source
                                      </a>
                                    )}
                                  </div>
                                  <div className="interp-citation-meta">
                                    {ev.section && <span>Section: <strong>{ev.section}</strong></span>}
                                    {ev.page_number && <span>Page {ev.page_number}</span>}
                                    <span>Chunk: <code>{ev.chunk_id}</code></span>
                                    {ev.retrieval_score !== null && ev.retrieval_score !== undefined && (
                                      <span>Retrieval Similarity: {Number(ev.retrieval_score).toFixed(4)}</span>
                                    )}
                                  </div>
                                  {ev.supporting_excerpt && (
                                    <blockquote className="interp-excerpt">&ldquo;{ev.supporting_excerpt}&rdquo;</blockquote>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        ) : (
                          <p className="interp-no-evidence">No supporting Stage 6 citations met the grounding criteria for this finding.</p>
                        )
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      )}
      </section>
      )}
    </div>
  );
}
