import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  ScanText,
  Save,
  Plus,
  Trash2,
  FileText,
  ShieldAlert,
  ChevronDown,
  ChevronUp,
  RefreshCw,
  Eye
} from 'lucide-react';
import {
  confirmReportById,
  extractReportById,
  updateReportValues
} from '../api/reportsApi';
import {
  applyCellEdit,
  buildRowFromAmbiguousFragment,
  formatStructuredReviewReasons,
  getRowIndicatorState,
  summarizeAmbiguousFragments
} from '../utils/reviewViewHelpers';

function confidenceBadge(item) {
  if (item.extractionMethod === 'manual_user_entry' || item.userAdded) {
    return <span className="status-chip backend-ready">Manual</span>;
  }
  if (item.confidence === null || item.confidence === undefined) {
    return (
      <span
        className="status-chip upcoming"
        title="Heuristic document extraction clarity score only (not clinical confidence)."
      >
        Unknown
      </span>
    );
  }
  const pct = `${(Number(item.confidence) * 100).toFixed(0)}%`;
  const cls = item.confidence >= 0.85 ? 'ready' : item.confidence >= 0.65 ? 'backend-ready' : 'warn-chip';
  return (
    <span
      className={`status-chip ${cls}`}
      title="Heuristic extraction clarity score only — NOT clinical measurement accuracy."
    >
      {pct} ({item.confidenceLevel})
    </span>
  );
}

export default function LabReportReviewPanel({
  report,
  onReportUpdated,
  extracting: externalExtracting = false
}) {
  const [rows, setRows] = useState([]);
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [runningExtract, setRunningExtract] = useState(false);
  const [showRawText, setShowRawText] = useState(false);
  const [showAmbiguous, setShowAmbiguous] = useState(false);
  const [expandedSnippetIds, setExpandedSnippetIds] = useState({});
  const [feedback, setFeedback] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    const incomingRows = (report?.structuredValues || []).map(v => ({
      ...v,
      value: v.value === null || v.value === undefined ? '' : String(v.value),
      unit: v.unit ?? '',
      referenceRange: v.referenceRange ?? '',
      reportedFlag: v.reportedFlag ?? ''
    }));
    setRows(incomingRows);
    if (report?.extractedText !== null && incomingRows.length === 0) {
      setShowRawText(true);
      if ((report?.extractionMeta?.ambiguousLines || []).length > 0) {
        setShowAmbiguous(true);
      }
    }
    setDirty(false);
    setError('');
  }, [report]);

  if (!report) return null;

  const isBusy = externalExtracting || runningExtract || saving || confirming;
  const needsReviewCount = rows.filter(r => r.reviewStatus === 'needs_review').length;
  const isConfirmed = report.processingStatus === 'confirmed';
  const ambiguousSummary = summarizeAmbiguousFragments(report.extractionMeta?.ambiguousLines || []);
  const filteredNonLabCount = report.extractionMeta?.extractionSummary?.filteredNonLabCount ?? 0;

  function updateCell(idx, field, val) {
    setRows(prev => applyCellEdit(prev, idx, field, val));
    setDirty(true);
    setFeedback('');
  }

  function handleAddManualRow() {
    setRows(prev => [
      ...prev,
      {
        itemId: `lab_usr_${Date.now()}_${prev.length}`,
        testName: '',
        originalTestName: '',
        value: '',
        originalValueText: '',
        unit: '',
        originalUnit: null,
        referenceRange: '',
        originalReferenceRange: null,
        reportedFlag: '',
        confidence: null,
        confidenceLevel: 'manual',
        sourceSnippet: '',
        pageNumber: 1,
        extractionMethod: 'manual_user_entry',
        reviewStatus: 'needs_review',
        reviewReasons: ['Manually added row; verify before confirming.'],
        reviewReasonDetails: [
          { code: 'manual_entry', label: 'Manual entry', explanation: 'Added manually during review.' }
        ],
        userEdited: true,
        userAdded: true
      }
    ]);
    setDirty(true);
    setFeedback('');
  }

  function handleAddFragmentAsRow(fragment) {
    setRows(prev => [...prev, buildRowFromAmbiguousFragment(fragment, prev.length)]);
    setDirty(true);
    setFeedback('Added fragment as an editable draft row in the review table. Enter/verify test details and save.');
  }

  function handleRemoveRow(idx) {
    setRows(prev => prev.filter((_, i) => i !== idx));
    setDirty(true);
    setFeedback('');
  }

  function toggleSnippet(rowKey) {
    setExpandedSnippetIds(prev => ({ ...prev, [rowKey]: !prev[rowKey] }));
  }

  async function handleRunExtraction() {
    setRunningExtract(true);
    setError('');
    setFeedback('');
    try {
      const res = await extractReportById(report.reportId);
      onReportUpdated?.(res.report);
      setFeedback('Document text extraction and structured classification completed.');
    } catch (err) {
      setError(err.message || 'Extraction failed.');
    } finally {
      setRunningExtract(false);
    }
  }

  function buildSavePayload() {
    return rows.map(r => ({
      itemId: r.itemId,
      testName: r.testName,
      value: r.value === '' ? null : Number(r.value),
      unit: r.unit === '' ? null : r.unit,
      referenceRange: r.referenceRange === '' ? null : r.referenceRange,
      referenceLow: r.referenceLow ?? null,
      referenceHigh: r.referenceHigh ?? null,
      reportedFlag: r.reportedFlag === '' ? null : r.reportedFlag,
      pageNumber: r.pageNumber || 1,
      originalTestName: r.originalTestName || undefined,
      originalValueText: r.originalValueText || undefined,
      sourceSnippet: r.sourceSnippet || undefined
    }));
  }

  async function handleSaveEdits() {
    setSaving(true);
    setError('');
    setFeedback('');
    try {
      const res = await updateReportValues(report.reportId, buildSavePayload());
      onReportUpdated?.(res.report);
      setDirty(false);
      setFeedback('Corrections saved to database. Original extracted text and source values remain preserved.');
    } catch (err) {
      setError(err.message || 'Could not save corrections.');
    } finally {
      setSaving(false);
    }
  }

  async function handleConfirmExtraction() {
    setConfirming(true);
    setError('');
    setFeedback('');
    try {
      if (dirty) {
        await updateReportValues(report.reportId, buildSavePayload());
      }
      const res = await confirmReportById(report.reportId);
      onReportUpdated?.(res.report);
      setDirty(false);
      setFeedback('Extracted laboratory table confirmed and persisted. Stage 7 interpretation is now unlocked.');
    } catch (err) {
      setError(err.message || 'Could not confirm extraction.');
    } finally {
      setConfirming(false);
    }
  }

  return (
    <div className="review-panel-wrap">
      {/* Status Header & Actions */}
      <div className="review-header-bar">
        <div>
          <div className="review-title-row">
            <h3>Extracted Laboratory Values</h3>
            <span className={`report-status-pill ${report.processingStatus}`}>
              {report.processingStatus.replace(/_/g, ' ')}
            </span>
          </div>
          {report.extractionMeta && (
            <div className="bench-cat-checks" style={{ marginTop: 6, marginBottom: 4 }}>
              <span className="pill ready">{rows.length} Detected Test(s)</span>
              <span className={`pill ${needsReviewCount > 0 ? 'warning' : 'success'}`}>
                {needsReviewCount} Needing Review
              </span>
              {filteredNonLabCount > 0 && (
                <span className="pill neutral">{filteredNonLabCount} Metadata/Header Line(s) Filtered</span>
              )}
              <span className="pill neutral">
                {report.extractionMeta.extractionMethod} ({report.extractionMeta.ocrEngine})
              </span>
            </div>
          )}
          <p className="review-sub">
            {report.extractionMeta
              ? `${report.extractionMeta.pageCount || 1} page(s) processed. ${rows.length - needsReviewCount} high-confidence prefilled row(s).`
              : 'Extraction has not been run on this document yet.'}
          </p>
        </div>

        <div className="ml-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={handleRunExtraction}
            disabled={isBusy}
          >
            <RefreshCw size={14} className={runningExtract || externalExtracting ? 'spin' : ''} />
            <span>{report.extractedText !== null ? 'Re-Run Extraction' : 'Extract Text & Values'}</span>
          </button>

          {report.extractedText !== null && (
            <>
              <button
                type="button"
                className="btn-secondary"
                onClick={handleSaveEdits}
                disabled={isBusy || !dirty}
              >
                <Save size={14} />
                <span>{saving ? 'Saving…' : 'Save Edits'}</span>
              </button>

              <button
                type="button"
                className="btn-primary"
                onClick={handleConfirmExtraction}
                disabled={isBusy || (isConfirmed && !dirty)}
              >
                <CheckCircle2 size={14} />
                <span>{confirming ? 'Preparing…' : isConfirmed && !dirty ? 'Confirmed' : 'Confirm & Explain My Report'}</span>
              </button>
            </>
          )}
        </div>
      </div>

      {error && (
        <div className="error-banner" style={{ marginTop: 12 }} role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={17} />
            <div>
              <strong>Review Action Failed</strong>
              <p>{error}</p>
            </div>
          </div>
        </div>
      )}

      {feedback && (
        <div className="info-banner" style={{ marginTop: 12 }} role="status">
          <CheckCircle2 size={16} />
          <span>{feedback}</span>
        </div>
      )}

      {/* Raw Text Disclosure Toggle */}
      {report.extractedText !== null && (
        <div className="raw-text-box">
          <button
            type="button"
            className="raw-text-toggle"
            onClick={() => setShowRawText(v => !v)}
          >
            <span className="raw-toggle-left">
              <ScanText size={15} />
              <strong>Preserved Original Extracted Text</strong>
              <span className="muted">(Read-only source transcript including metadata &amp; headers)</span>
            </span>
            {showRawText ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
          </button>
          {showRawText && (
            <pre className="raw-text-pre">
              {report.extractedText.trim() ? report.extractedText : '(No text was detected in this document.)'}
            </pre>
          )}
        </div>
      )}

      {/* Collapsible Ambiguous Text Fragments Panel */}
      {ambiguousSummary.total > 0 && (
        <div className="ambiguous-drawer">
          <button
            type="button"
            className="ambiguous-drawer-toggle"
            onClick={() => setShowAmbiguous(v => !v)}
            aria-expanded={showAmbiguous}
          >
            <span className="raw-toggle-left">
              <AlertTriangle size={15} />
              <strong>
                {ambiguousSummary.total} ambiguous text fragment{ambiguousSummary.total === 1 ? '' : 's'}
              </strong>
              <span className="muted">
                {ambiguousSummary.possibleMetadata.length > 0
                  ? `(${ambiguousSummary.ambiguousLab.length} ambiguous lab, ${ambiguousSummary.possibleMetadata.length} possible metadata)`
                  : '(Inspect or add manually if needed)'}
              </span>
            </span>
            <span className="ambiguous-toggle-action">
              {showAmbiguous ? 'Hide Details' : 'Inspect Fragments'}
              {showAmbiguous ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </span>
          </button>

          {showAmbiguous && (
            <div className="ambiguous-drawer-body">
              {ambiguousSummary.ambiguousLab.map((frag, i) => (
                <div key={`amb_${i}`} className="ambiguous-fragment-card">
                  <div className="ambiguous-fragment-main">
                    <div className="ambiguous-fragment-badges">
                      <span className="status-chip warn-chip">
                        {frag.reasonCode === 'possible_flag_as_test_name'
                          ? 'Possible Flag / Column Shift'
                          : frag.reasonCode === 'possible_column_misalignment'
                            ? 'Possible Column Misalignment'
                            : 'Ambiguous Lab Text'}
                      </span>
                      <span className="topic-tag">Page {frag.pageNumber || 1}</span>
                    </div>
                    <code className="ambiguous-fragment-text">{frag.text}</code>
                    <p className="ambiguous-fragment-reason">{frag.reason}</p>
                  </div>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => handleAddFragmentAsRow(frag)}
                    disabled={isBusy}
                  >
                    <Plus size={13} />
                    <span>Add as Lab Row</span>
                  </button>
                </div>
              ))}

              {ambiguousSummary.possibleMetadata.map((frag, i) => (
                <div key={`meta_${i}`} className="ambiguous-fragment-card meta-fragment">
                  <div className="ambiguous-fragment-main">
                    <div className="ambiguous-fragment-badges">
                      <span className="status-chip neutral-chip">Possible Metadata</span>
                      <span className="topic-tag">Page {frag.pageNumber || 1}</span>
                    </div>
                    <code className="ambiguous-fragment-text">{frag.text}</code>
                    <p className="ambiguous-fragment-reason">{frag.reason}</p>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => handleAddFragmentAsRow(frag)}
                    disabled={isBusy}
                  >
                    <Plus size={13} />
                    <span>Add Manually</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Structured Review Table — Responsive Zero-Clipping Layout */}
      {report.extractedText !== null && (
        <div className="review-table-section">
          {rows.length === 0 ? (
            <div className="empty-eval-card" style={{ marginTop: 12, padding: '24px 16px' }}>
              <FileText size={24} />
              <h3>Could Not Reliably Parse Automatic Lab Rows</h3>
              <p>
                We preserved the extracted report text above. Inspect the raw transcript or ambiguous fragments (or re-upload a sharper PDF/image), or add rows manually as a fallback.
              </p>
              <div className="ml-actions" style={{ justifyContent: 'center', marginTop: 8 }}>
                <button type="button" className="btn-secondary" onClick={handleRunExtraction} disabled={isBusy}>
                  <RefreshCw size={14} /> Re-Run Extraction
                </button>
                <button type="button" className="btn-ghost" onClick={handleAddManualRow}>
                  <Plus size={14} /> Manual Fallback Row
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="review-responsive-wrap" style={{ marginTop: 12 }}>
                <table className="data-table review-table review-table-v2">
                  <thead>
                    <tr>
                      <th className="col-test">Test Name</th>
                      <th className="col-val">Result</th>
                      <th className="col-unit">Unit</th>
                      <th className="col-range">Reference Range &amp; Flag</th>
                      <th className="col-status">Review Status &amp; Reasons</th>
                      <th className="num col-act">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row, idx) => {
                      const rowKey = row.itemId || idx;
                      const indicator = getRowIndicatorState(row);
                      const reasons = formatStructuredReviewReasons(row);
                      const showSnippet = Boolean(expandedSnippetIds[rowKey]);
                      return (
                        <tr
                          key={rowKey}
                          className={indicator.tone === 'needs_review' ? 'review-row-warn' : ''}
                        >
                          <td data-label="Test Name" className="col-test">
                            <textarea
                              rows={row.testName && row.testName.length > 26 ? 2 : 1}
                              className={`cell-input cell-test-name ${!row.testName ? 'input-missing' : ''}`}
                              value={row.testName}
                              title={row.testName}
                              placeholder="Enter test name"
                              onChange={e => updateCell(idx, 'testName', e.target.value)}
                              aria-label={`Test name row ${idx + 1}`}
                            />
                            <div className="row-trace-line">
                              {row.originalTestName && row.originalTestName !== row.testName && (
                                <span className="orig-subtext" title={`Original OCR label: ${row.originalTestName}`}>
                                  Orig: {row.originalTestName}
                                </span>
                              )}
                              <span className="orig-subtext">Pg {row.pageNumber || 1}</span>
                              {row.userEdited && <span className="edited-pill">Edited</span>}
                            </div>
                          </td>

                          <td data-label="Result" className="col-val">
                            <input
                              type="text"
                              className={`cell-input cell-fluid mono ${row.value === '' ? 'input-missing' : ''}`}
                              value={row.value}
                              placeholder={row.originalValueText || 'Missing'}
                              onChange={e => updateCell(idx, 'value', e.target.value)}
                              aria-label={`Result value row ${idx + 1}`}
                            />
                            {row.originalValueText && (
                              <div className="orig-subtext mono">Printed: {row.originalValueText}</div>
                            )}
                          </td>

                          <td data-label="Unit" className="col-unit">
                            <input
                              type="text"
                              className={`cell-input cell-fluid ${!row.unit ? 'input-missing' : ''}`}
                              value={row.unit}
                              placeholder="Missing"
                              onChange={e => updateCell(idx, 'unit', e.target.value)}
                              aria-label={`Unit row ${idx + 1}`}
                            />
                            {row.originalUnit && row.originalUnit !== row.unit && (
                              <div className="orig-subtext">Orig: {row.originalUnit}</div>
                            )}
                          </td>

                          <td data-label="Reference Range & Flag" className="col-range">
                            <div className="range-flag-stack">
                              <input
                                type="text"
                                className={`cell-input cell-fluid ${!row.referenceRange ? 'input-missing' : ''}`}
                                value={row.referenceRange}
                                placeholder="Range missing"
                                onChange={e => updateCell(idx, 'referenceRange', e.target.value)}
                                aria-label={`Reference range row ${idx + 1}`}
                              />
                              <input
                                type="text"
                                className="cell-input cell-flag-inline"
                                value={row.reportedFlag}
                                placeholder="Flag"
                                title="Reported abnormal flag (High/Low/*)"
                                onChange={e => updateCell(idx, 'reportedFlag', e.target.value)}
                                aria-label={`Flag row ${idx + 1}`}
                              />
                            </div>
                          </td>

                          <td data-label="Review & Confidence" className="col-status">
                            <div className="review-status-cluster">
                              <span className={`report-status-pill ${indicator.tone}`}>
                                {indicator.label}
                              </span>
                              {confidenceBadge(row)}
                            </div>
                            {reasons.length > 0 && (
                              <ul className="review-reasons-list" title={reasons.map(r => r.explanation).join(' | ')}>
                                {reasons.map(r => (
                                  <li key={r.code} title={r.explanation}>
                                    {r.label}
                                  </li>
                                ))}
                              </ul>
                            )}
                            {showSnippet && row.sourceSnippet && (
                              <div className="row-snippet-box">
                                <code>{row.sourceSnippet}</code>
                              </div>
                            )}
                          </td>

                          <td data-label="Actions" className="num col-act">
                            <div className="row-actions-vertical">
                              {row.sourceSnippet && (
                                <button
                                  type="button"
                                  className="btn-ghost"
                                  onClick={() => toggleSnippet(rowKey)}
                                  title="Inspect original extracted source snippet"
                                >
                                  <Eye size={14} />
                                </button>
                              )}
                              <button
                                type="button"
                                className="btn-ghost danger-ghost"
                                onClick={() => handleRemoveRow(idx)}
                                title="Remove row"
                              >
                                <Trash2 size={14} />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="review-table-footer">
                <button type="button" className="btn-ghost" onClick={handleAddManualRow}>
                  <Plus size={14} /> Add Missing Lab Row
                </button>
                <span className="muted" style={{ fontSize: 11.5 }}>
                  Original OCR text and printed tokens are preserved separately from user edits.
                </span>
              </div>
            </>
          )}
        </div>
      )}

      <div className="safety-micro-box" style={{ marginTop: 14 }}>
        <ShieldAlert size={16} />
        <span>
          <strong>Extraction Clarity vs. Clinical Validity:</strong> Extraction confidence is a heuristic measure of OCR/layout clarity only. Review flagged items and click <strong>Confirm Extraction</strong> to unlock Stage 7 evidence-grounded interpretation.
        </span>
      </div>
    </div>
  );
}
