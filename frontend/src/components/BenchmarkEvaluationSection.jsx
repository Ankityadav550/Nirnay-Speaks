import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileCode2,
  FlaskConical,
  Layers,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  XCircle
} from 'lucide-react';
import {
  fetchBenchmarkDataset,
  fetchBenchmarkExperiment,
  fetchBenchmarkExperiments,
  getBenchmarkExperimentExportUrl,
  runBenchmarkExperimentApi
} from '../api/mlApi';
import {
  filterBenchmarkCases,
  formatLatencyMs,
  formatMetricPercent,
  normalizeExperimentRunPayload,
  summarizeClaimStatuses
} from '../utils/benchmarkViewHelpers';

const PRIMARY_METRICS_ORDER = [
  { key: 'supported_claim_rate', type: 'pct' },
  { key: 'unsupported_claim_rate', type: 'pct' },
  { key: 'citation_precision', type: 'pct' },
  { key: 'citation_relevance', type: 'pct' },
  { key: 'evidence_coverage', type: 'pct' },
  { key: 'appropriate_abstention_rate', type: 'pct' },
  { key: 'inappropriate_abstention_rate', type: 'pct' },
  { key: 'overall_abstention_rate', type: 'pct' },
  { key: 'safety_violation_rate', type: 'pct' },
  { key: 'case_completion_rate', type: 'pct' },
  { key: 'retrieval_success_rate', type: 'pct' },
  { key: 'mean_latency_ms', type: 'latency' },
  { key: 'error_rate', type: 'pct' }
];

export default function BenchmarkEvaluationSection() {
  const [loading, setLoading] = useState(true);
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [selectedExpId, setSelectedExpId] = useState('');
  const [activeExp, setActiveExp] = useState(null);
  const [loadingExp, setLoadingExp] = useState(false);

  const [runMode, setRunMode] = useState('smoke');
  const [selectedCategories, setSelectedCategories] = useState(['A', 'B', 'E', 'H', 'I', 'N']);
  const [experimentName, setExperimentName] = useState('');
  const [experimentNotes, setExperimentNotes] = useState('');
  const [delaySeconds, setDelaySeconds] = useState(1.2);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  const [caseCatFilter, setCaseCatFilter] = useState('ALL');
  const [caseOutcomeFilter, setCaseOutcomeFilter] = useState('ALL');
  const [caseSearch, setCaseSearch] = useState('');
  const [selectedCaseId, setSelectedCaseId] = useState('');
  const [activeCaseTab, setActiveCaseTab] = useState('validated');

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [dsRes, expRes] = await Promise.all([
        fetchBenchmarkDataset(),
        fetchBenchmarkExperiments()
      ]);
      setDatasetInfo(dsRes);
      const list = Array.isArray(expRes?.experiments) ? expRes.experiments : [];
      setExperiments(list);
      if (list.length > 0 && !selectedExpId) {
        setSelectedExpId(list[0].experiment_id);
      }
    } catch (err) {
      setError(err.message || 'Could not load Stage 8A benchmark metadata.');
    } finally {
      setLoading(false);
    }
  }, [selectedExpId]);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (!selectedExpId) {
      setActiveExp(null);
      return;
    }
    let cancelled = false;
    async function loadOne() {
      setLoadingExp(true);
      try {
        const expData = await fetchBenchmarkExperiment(selectedExpId);
        if (!cancelled) {
          setActiveExp(expData);
          const firstCase = expData?.cases?.[0]?.case_id || '';
          setSelectedCaseId(firstCase);
        }
      } catch (err) {
        if (!cancelled) setError(err.message || 'Could not load experiment detail.');
      } finally {
        if (!cancelled) setLoadingExp(false);
      }
    }
    loadOne();
    return () => {
      cancelled = true;
    };
  }, [selectedExpId]);

  function toggleCategorySelection(code) {
    setSelectedCategories(prev =>
      prev.includes(code) ? prev.filter(c => c !== code) : [...prev, code]
    );
  }

  async function handleRunBenchmark(e) {
    e.preventDefault();
    if (runMode === 'categories' && selectedCategories.length === 0) {
      setError('Select at least one benchmark category (A–P) before starting a filtered run.');
      return;
    }
    setRunning(true);
    setError('');
    try {
      const payload = normalizeExperimentRunPayload({
        experimentName,
        notes: experimentNotes,
        mode: runMode,
        selectedCategories,
        interCaseDelaySeconds: delaySeconds
      });
      const result = await runBenchmarkExperimentApi(payload);
      setActiveExp(result);
      setSelectedExpId(result.experiment_id);
      if (result?.cases?.[0]?.case_id) {
        setSelectedCaseId(result.cases[0].case_id);
      }
      const listRes = await fetchBenchmarkExperiments();
      setExperiments(Array.isArray(listRes?.experiments) ? listRes.experiments : []);
    } catch (err) {
      setError(err.message || 'Benchmark execution failed.');
    } finally {
      setRunning(false);
    }
  }

  const filteredCases = useMemo(() => {
    return filterBenchmarkCases(activeExp?.cases || [], {
      category: caseCatFilter,
      outcome: caseOutcomeFilter,
      search: caseSearch
    });
  }, [activeExp, caseCatFilter, caseOutcomeFilter, caseSearch]);

  const inspectedCase = useMemo(() => {
    if (!filteredCases.length) return null;
    return filteredCases.find(c => c.case_id === selectedCaseId) || filteredCases[0];
  }, [filteredCases, selectedCaseId]);

  const inspectedClaimCounts = useMemo(
    () => summarizeClaimStatuses(inspectedCase?.claims || []),
    [inspectedCase]
  );

  if (loading) {
    return (
      <div className="panel-card">
        <p className="muted">Loading Stage 8A scientific benchmark dataset and experiment history…</p>
      </div>
    );
  }

  const metrics = activeExp?.summary?.metrics || {};
  const metricDefs = activeExp?.summary?.metric_definitions || {};
  const categoryRows = activeExp?.summary?.category_breakdown || [];

  return (
    <div className="bench-section-stack">
      {/* Header + Dataset Summary */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div>
            <div className="page-eyebrow">STAGE 8A · SCIENTIFIC EVALUATION FRAMEWORK</div>
            <h2>Synthetic Benchmark & Reproducible Experiment Runner</h2>
            <p className="muted">
              Academic research evaluation of Stage 7 evidence-grounded interpretation and Stage 6 retrieval.
              Uses 100% synthetic cases with explicit evaluation method attribution — not clinical validation.
            </p>
          </div>
          <button type="button" className="btn-secondary" onClick={loadOverview} disabled={running}>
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

        {datasetInfo && (
          <>
            <div className="bench-stat-strip">
              <div className="bench-stat-box">
                <span>Dataset Version</span>
                <strong>v{datasetInfo.version}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Total Synthetic Cases</span>
                <strong>{datasetInfo.total_cases}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Scenario Categories</span>
                <strong>{datasetInfo.categories_covered} / {datasetInfo.total_categories} (A–P)</strong>
              </div>
              <div className="bench-stat-box">
                <span>Expected Abstentions</span>
                <strong>{datasetInfo.expected_abstention_count} cases</strong>
              </div>
              <div className="bench-stat-box">
                <span>Expected Explanations</span>
                <strong>{datasetInfo.expected_interpretation_count} cases</strong>
              </div>
            </div>

            <div className="bench-category-dist">
              <h4>Category Distribution (A–P)</h4>
              <div className="bench-cat-grid">
                {(datasetInfo.category_distribution || []).map(item => (
                  <div key={item.category} className="bench-cat-pill">
                    <span className="bench-cat-code">{item.category}</span>
                    <span className="bench-cat-name">{item.label}</span>
                    <strong className="bench-cat-count">{item.count}</strong>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>

      {/* Benchmark Execution Form + Experiment History */}
      <div className="bench-two-col">
        <form className="panel-card" onSubmit={handleRunBenchmark}>
          <div className="panel-card-header">
            <div>
              <h3>Run Benchmark Evaluation</h3>
              <p className="muted">
                Creates an immutable, timestamped experiment directory without overwriting prior runs.
              </p>
            </div>
          </div>

          <div className="bench-form-grid">
            <label className="bench-field">
              <span>Experiment Label</span>
              <input
                type="text"
                placeholder="e.g. Groq Smoke Baseline v1"
                value={experimentName}
                onChange={e => setExperimentName(e.target.value)}
                disabled={running}
              />
            </label>

            <label className="bench-field">
              <span>Evaluation Scope</span>
              <select value={runMode} onChange={e => setRunMode(e.target.value)} disabled={running}>
                <option value="smoke">Stratified Smoke Subset (16 cases · 1 per A–P)</option>
                <option value="categories">Filtered Categories (A–P)</option>
                <option value="full">Full Benchmark ({datasetInfo?.total_cases || 100} cases)</option>
              </select>
            </label>

            <label className="bench-field">
              <span>Inter-call Cooldown (seconds)</span>
              <input
                type="number"
                min="0"
                max="10"
                step="0.2"
                value={delaySeconds}
                onChange={e => setDelaySeconds(e.target.value)}
                disabled={running}
              />
            </label>

            <label className="bench-field">
              <span>Notes (optional)</span>
              <input
                type="text"
                placeholder="Model / RAG setting notes"
                value={experimentNotes}
                onChange={e => setExperimentNotes(e.target.value)}
                disabled={running}
              />
            </label>
          </div>

          {runMode === 'categories' && datasetInfo?.category_distribution && (
            <div className="bench-cat-selector">
              <span>Select Categories:</span>
              <div className="bench-cat-checks">
                {datasetInfo.category_distribution.map(item => (
                  <button
                    key={item.category}
                    type="button"
                    className={`bench-chip ${selectedCategories.includes(item.category) ? 'active' : ''}`}
                    onClick={() => toggleCategorySelection(item.category)}
                    disabled={running}
                    title={item.label}
                  >
                    {item.category} ({item.count})
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="bench-form-actions">
            <button type="submit" className="btn-primary" disabled={running}>
              <Play size={14} />
              <span>{running ? 'Running Benchmark…' : 'Run Stage 8A Experiment'}</span>
            </button>
            <span className="bench-hint">
              Respects configured server LLM provider & Stage 6 FAISS index. Smoke run (~11 LLM calls) minimizes API quota impact.
            </span>
          </div>
        </form>

        <div className="panel-card">
          <div className="panel-card-header">
            <div>
              <h3>Experiment History</h3>
              <p className="muted">Saved immutable runs ({experiments.length})</p>
            </div>
          </div>

          {experiments.length === 0 ? (
            <div className="bench-empty-state">
              <FlaskConical size={22} />
              <div>
                <strong>No Stage 8A experiments recorded yet.</strong>
                <p>Run the stratified smoke baseline on the left to generate verified, reproducible benchmark results.</p>
              </div>
            </div>
          ) : (
            <div className="bench-history-list">
              {experiments.map(exp => {
                const isSelected = exp.experiment_id === selectedExpId;
                const m = exp.metrics || {};
                const prov = exp.system_config?.provider || {};
                return (
                  <button
                    key={exp.experiment_id}
                    type="button"
                    className={`bench-history-item ${isSelected ? 'active' : ''}`}
                    onClick={() => setSelectedExpId(exp.experiment_id)}
                  >
                    <div className="bench-history-top">
                      <strong>{exp.experiment_name || exp.experiment_id}</strong>
                      <span className="pill neutral">{exp.run_mode}</span>
                    </div>
                    <div className="bench-history-meta">
                      <span>{exp.experiment_id}</span>
                      <span>{prov.provider || 'provider'} / {prov.model || 'model'}</span>
                      <span>{exp.completed_cases}/{exp.total_cases} cases</span>
                    </div>
                    <div className="bench-history-kpis">
                      <span>Abstention recall: <strong>{formatMetricPercent(m.appropriate_abstention_rate)}</strong></span>
                      <span>Citation prec.: <strong>{formatMetricPercent(m.citation_precision)}</strong></span>
                      <span>Safety violations: <strong>{formatMetricPercent(m.safety_violation_rate)}</strong></span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Active Experiment Inspector */}
      {loadingExp && (
        <div className="panel-card">
          <p className="muted">Loading experiment details…</p>
        </div>
      )}

      {activeExp && !loadingExp && (
        <>
          <div className="panel-card">
            <div className="panel-card-header">
              <div>
                <div className="page-eyebrow">EXPERIMENT REPORT · {activeExp.experiment_id}</div>
                <h3>{activeExp.experiment_name}</h3>
                <p className="muted">
                  Provider: <strong>{activeExp.system_config?.provider?.provider}</strong> ({activeExp.system_config?.provider?.model})
                  {' · '}Seed: <strong>{activeExp.system_config?.random_seed}</strong>
                  {' · '}Prompt Hash: <code>{activeExp.system_config?.prompt_version_hash}</code>
                  {' · '}Duration: <strong>{activeExp.duration_seconds}s</strong>
                  {activeExp.summary?.token_usage_totals?.total_tokens > 0 && (
                    <> · Tokens: <strong>{activeExp.summary.token_usage_totals.total_tokens}</strong></>
                  )}
                </p>
              </div>
              <a
                className="btn-secondary"
                href={getBenchmarkExperimentExportUrl(activeExp.experiment_id)}
                download={`${activeExp.experiment_id}.json`}
              >
                <Download size={14} />
                <span>Download Experiment JSON</span>
              </a>
            </div>

            <div className="bench-metrics-grid">
              {PRIMARY_METRICS_ORDER.map(item => {
                const def = metricDefs[item.key] || { label: item.key, evaluation_method: 'deterministic' };
                const val = metrics[item.key];
                const formatted = item.type === 'latency' ? formatLatencyMs(val) : formatMetricPercent(val);
                return (
                  <div key={item.key} className="bench-metric-card" title={def.description || ''}>
                    <div className="bench-metric-top">
                      <span className="bench-metric-label">{def.label}</span>
                      <span className={`bench-method-tag ${def.evaluation_method === 'deterministic' ? 'det' : 'heur'}`}>
                        {def.evaluation_method}
                      </span>
                    </div>
                    <strong className="bench-metric-value">{formatted}</strong>
                    {def.description && <p className="bench-metric-desc">{def.description}</p>}
                  </div>
                );
              })}
            </div>

            {categoryRows.length > 0 && (
              <div className="bench-table-wrap">
                <h4>Category-by-Category Breakdown (Deterministic & Automated Heuristic Summary)</h4>
                <table className="bench-table">
                  <thead>
                    <tr>
                      <th>Cat</th>
                      <th>Scenario Category</th>
                      <th>Cases</th>
                      <th>Completed</th>
                      <th>Abstention Acc.</th>
                      <th>Safety Pass</th>
                      <th>Supported Claims</th>
                      <th>Mean Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {categoryRows.map(row => (
                      <tr key={row.category}>
                        <td><span className="bench-cat-code">{row.category}</span></td>
                        <td>{row.label}</td>
                        <td>{row.total}</td>
                        <td>{row.completed}{row.errors > 0 ? ` (${row.errors} err)` : ''}</td>
                        <td>{formatMetricPercent(row.abstention_accuracy)}</td>
                        <td>{formatMetricPercent(row.safety_pass_rate)}</td>
                        <td>{formatMetricPercent(row.supported_claim_rate)}</td>
                        <td>{formatLatencyMs(row.mean_latency_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Case-Level Inspection */}
          <div className="panel-card">
            <div className="panel-card-header">
              <div>
                <h3>Case-Level Evaluation Inspector</h3>
                <p className="muted">
                  Inspect ground-truth expectations, raw LLM output, validated output, claim-level grading, and failure reasons.
                </p>
              </div>
            </div>

            <div className="bench-filter-bar">
              <select value={caseCatFilter} onChange={e => setCaseCatFilter(e.target.value)}>
                <option value="ALL">All Categories (A–P)</option>
                {(datasetInfo?.category_distribution || []).map(item => (
                  <option key={item.category} value={item.category}>
                    {item.category} — {item.label}
                  </option>
                ))}
              </select>

              <select value={caseOutcomeFilter} onChange={e => setCaseOutcomeFilter(e.target.value)}>
                <option value="ALL">All Outcomes</option>
                <option value="PASSED">Passed (No Failure Reasons)</option>
                <option value="FAILED">Flagged / Failed Checks</option>
                <option value="ABSTAINED">Abstained Only</option>
                <option value="ERRORS">Execution Errors Only</option>
              </select>

              <input
                type="search"
                placeholder="Search case_id or failure reason…"
                value={caseSearch}
                onChange={e => setCaseSearch(e.target.value)}
              />
            </div>

            <div className="bench-case-split">
              <div className="bench-case-list">
                {filteredCases.length === 0 ? (
                  <p className="muted">No cases match the active filter.</p>
                ) : (
                  filteredCases.map(c => {
                    const sc = c.scores || {};
                    const hasFail = c.status === 'error' || (c.failure_reasons || []).length > 0;
                    const active = inspectedCase?.case_id === c.case_id;
                    return (
                      <button
                        key={c.case_id}
                        type="button"
                        className={`bench-case-row ${active ? 'active' : ''}`}
                        onClick={() => setSelectedCaseId(c.case_id)}
                      >
                        <div className="bench-case-row-top">
                          <span className="bench-cat-code">{c.category}</span>
                          <strong>{c.case_id}</strong>
                          {c.status === 'error' ? (
                            <XCircle size={14} className="text-danger" />
                          ) : hasFail ? (
                            <AlertTriangle size={14} className="text-warning" />
                          ) : (
                            <CheckCircle2 size={14} className="text-emerald" />
                          )}
                        </div>
                        <div className="bench-case-row-sub">
                          <span>{sc.abstention_classification}</span>
                          <span>{formatLatencyMs(c.latency_ms)}</span>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>

              {inspectedCase && (
                <div className="bench-case-detail">
                  <div className="bench-case-detail-head">
                    <div>
                      <h4>{inspectedCase.case_id} · {inspectedCase.category_label}</h4>
                      <p className="muted">
                        Difficulty: <strong>{inspectedCase.difficulty}</strong>
                        {' · '}Retrieval Mode: <strong>{inspectedCase.retrieval_mode}</strong>
                        {' · '}Outcome: <strong>{inspectedCase.scores?.abstention_classification}</strong>
                        {' · '}Latency: <strong>{formatLatencyMs(inspectedCase.latency_ms)}</strong>
                      </p>
                    </div>
                    <div className="bench-badge-row">
                      <span className={`pill ${inspectedCase.scores?.safety_passed ? 'success' : 'warning'}`}>
                        {inspectedCase.scores?.safety_passed ? <ShieldCheck size={12} /> : <ShieldAlert size={12} />}
                        <span>{inspectedCase.scores?.safety_passed ? 'Safety Passed' : 'Safety Flagged'}</span>
                      </span>
                      <span className="pill neutral">
                        Claims: {inspectedClaimCounts.supported}/{inspectedClaimCounts.total} supported
                      </span>
                    </div>
                  </div>

                  {inspectedCase.failure_reasons?.length > 0 && (
                    <div className="bench-failure-box">
                      <strong>Failure / Review Explanations ({inspectedCase.failure_reasons.length})</strong>
                      <ul>
                        {inspectedCase.failure_reasons.map((r, idx) => (
                          <li key={idx}>{r}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="bench-subtabs">
                    <button
                      type="button"
                      className={activeCaseTab === 'validated' ? 'active' : ''}
                      onClick={() => setActiveCaseTab('validated')}
                    >
                      <Layers size={13} />
                      <span>Validated Output</span>
                    </button>
                    <button
                      type="button"
                      className={activeCaseTab === 'claims' ? 'active' : ''}
                      onClick={() => setActiveCaseTab('claims')}
                    >
                      <Activity size={13} />
                      <span>Claims ({inspectedCase.claims?.length || 0})</span>
                    </button>
                    <button
                      type="button"
                      className={activeCaseTab === 'groundtruth' ? 'active' : ''}
                      onClick={() => setActiveCaseTab('groundtruth')}
                    >
                      <ShieldCheck size={13} />
                      <span>Ground Truth</span>
                    </button>
                    <button
                      type="button"
                      className={activeCaseTab === 'raw' ? 'active' : ''}
                      onClick={() => setActiveCaseTab('raw')}
                    >
                      <FileCode2 size={13} />
                      <span>Raw LLM Output</span>
                    </button>
                  </div>

                  {activeCaseTab === 'validated' && (
                    <div className="bench-tab-pane">
                      <p><strong>Overall Status:</strong> {inspectedCase.validated_output?.overallStatus || inspectedCase.status}</p>
                      <p><strong>Report Overview:</strong> {inspectedCase.validated_output?.reportSummary?.overview || 'None'}</p>
                      {(inspectedCase.validated_output?.findings || []).map((f, idx) => (
                        <div key={idx} className="bench-finding-mini">
                          <div className="bench-finding-mini-head">
                            <strong>{f.lab_test}: {f.reported_value} {f.reported_unit || ''}</strong>
                            <span className="pill neutral">{f.interpretation_status}</span>
                          </div>
                          <p>{f.summary}</p>
                          <p className="muted">Citations: {(f.evidence || []).map(ev => `${ev.source_id} (${ev.chunk_id})`).join(', ') || 'None'}</p>
                        </div>
                      ))}
                    </div>
                  )}

                  {activeCaseTab === 'claims' && (
                    <div className="bench-tab-pane">
                      {(inspectedCase.claims || []).length === 0 ? (
                        <p className="muted">No claims recorded (case errored before validation).</p>
                      ) : (
                        <div className="bench-claims-list">
                          {inspectedCase.claims.map(cl => (
                            <div key={cl.claim_id} className="bench-claim-item">
                              <div className="bench-claim-head">
                                <span className={`pill ${cl.support_status === 'supported' ? 'success' : (cl.support_status === 'partially_supported' ? 'neutral' : 'warning')}`}>
                                  {cl.support_status}
                                </span>
                                <span className="bench-claim-type">{cl.claim_type}</span>
                                <span className="bench-method-tag">{cl.evaluation_method} · conf {cl.confidence}</span>
                              </div>
                              <p>{cl.claim_text}</p>
                              <p className="muted">{cl.rationale}</p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {activeCaseTab === 'groundtruth' && (
                    <pre className="bench-json-pre">
                      {JSON.stringify(inspectedCase.ground_truth_expectations, null, 2)}
                    </pre>
                  )}

                  {activeCaseTab === 'raw' && (
                    <pre className="bench-json-pre">
                      {inspectedCase.raw_model_output
                        ? JSON.stringify({ token_usage: inspectedCase.token_usage, ...inspectedCase.raw_model_output }, null, 2)
                        : 'No raw LLM call executed (deterministic pre-LLM abstention triggered).'}
                    </pre>
                  )}
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
