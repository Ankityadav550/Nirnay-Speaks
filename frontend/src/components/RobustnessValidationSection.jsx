import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FlaskConical,
  GitCompare,
  Play,
  RefreshCw,
  ShieldCheck
} from 'lucide-react';
import {
  fetchBenchmarkExperiments,
  fetchStage8bExperiments,
  fetchStage8cComparison,
  fetchStage8cComparisons,
  fetchStage8dMetricDictionary,
  fetchStage8dRun,
  fetchStage8dRuns,
  getStage8dCsvExportUrl,
  getStage8dJsonExportUrl,
  runStage8cComparisonApi,
  runStage8dValidationApi
} from '../api/mlApi';
import { formatLatencyMs, formatMetricPercent } from '../utils/benchmarkViewHelpers';

export default function RobustnessValidationSection() {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [s8aExps, setS8aExps] = useState([]);
  const [s8bExps, setS8bExps] = useState([]);
  const [s8cList, setS8cList] = useState([]);
  const [activeCmp, setActiveCmp] = useState(null);
  const [s8dList, setS8dList] = useState([]);
  const [activeRob, setActiveRob] = useState(null);
  const [metricDict, setMetricDict] = useState([]);

  const [runningCmp, setRunningCmp] = useState(false);
  const [runningRob, setRunningRob] = useState(false);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [aRes, bRes, cRes, dRes, dictRes] = await Promise.all([
        fetchBenchmarkExperiments(),
        fetchStage8bExperiments(),
        fetchStage8cComparisons(),
        fetchStage8dRuns(),
        fetchStage8dMetricDictionary()
      ]);
      const a = aRes?.experiments || [];
      const b = (bRes?.experiments || []).filter(x => x.stage8b_audit);
      const c = cRes?.comparisons || [];
      const d = dRes?.runs || [];
      setS8aExps(a);
      setS8bExps(b);
      setS8cList(c);
      setS8dList(d);
      setMetricDict(dictRes?.metrics || []);

      if (c.length > 0 && !activeCmp) {
        const fullC = await fetchStage8cComparison(c[0].comparison_id);
        setActiveCmp(fullC);
      }
      if (d.length > 0 && !activeRob) {
        const fullD = await fetchStage8dRun(d[0].run_id);
        setActiveRob(fullD);
      }
    } catch (err) {
      setError(err.message || 'Could not load consolidated validation overview.');
    } finally {
      setLoading(false);
    }
  }, [activeCmp, activeRob]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  async function handleRunComparison() {
    setRunningCmp(true);
    setError('');
    try {
      const res = await runStage8cComparisonApi({
        comparisonName: 'Stage 8C Comparative Evaluation (RAG vs No-RAG vs Strict Floor)',
        maxCases: 6,
        smokeSubset: true,
        interCaseDelaySeconds: 1.5
      });
      setActiveCmp(res);
      await loadAll();
    } catch (err) {
      setError(err.message || 'Stage 8C comparative evaluation failed.');
    } finally {
      setRunningCmp(false);
    }
  }

  async function handleRunRobustness() {
    setRunningRob(true);
    setError('');
    try {
      const res = await runStage8dValidationApi({
        runName: 'Stage 8D Final Robustness & Reproducibility Validation',
        repeats: 3,
        interCallDelaySeconds: 1.5
      });
      setActiveRob(res);
      await loadAll();
    } catch (err) {
      setError(err.message || 'Stage 8D robustness suite failed.');
    } finally {
      setRunningRob(false);
    }
  }

  if (loading) {
    return (
      <div className="panel-card">
        <p className="muted">Loading consolidated Stages 8A–8D validation summary…</p>
      </div>
    );
  }

  const latest8a = s8aExps[0];
  const latest8b = s8bExps[0];

  return (
    <div className="bench-section-stack">
      {/* Consolidated Research Disclaimer + Multi-Stage Matrix */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div>
            <div className="page-eyebrow">CONSOLIDATED EVALUATION · STAGES 8A – 8D</div>
            <h2>Reproducibility, Comparative Evaluation & Robustness Validation</h2>
            <p className="muted">
              Unified academic evaluation console distinguishing synthetic benchmark checks, automated claim heuristics,
              human-reviewed overrides, external API failures, and repeatability checks. Not a clinical validation certificate.
            </p>
          </div>
          <button type="button" className="btn-secondary" onClick={loadAll} disabled={runningCmp || runningRob}>
            <RefreshCw size={14} />
            <span>Refresh</span>
          </button>
        </div>

        <div className="bench-cat-checks" style={{ marginTop: '8px' }}>
          <span className="pill neutral">Synthetic Benchmark Only</span>
          <span className="pill neutral">Automated Claim Heuristics</span>
          <span className="pill success">Human-Reviewed Overrides Preserved</span>
          <span className="pill warning">API Failures Isolated from Model Scores</span>
          <span className="pill neutral">Not Clinical Certification</span>
        </div>

        {error && (
          <div className="alert-banner warning" style={{ marginTop: '12px' }}>
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        )}

        <div className="bench-stat-strip">
          <div className="bench-stat-box">
            <span>Stage 8A Runs ({s8aExps.length})</span>
            <strong>
              {latest8a
                ? `${latest8a.completed_cases}/${latest8a.total_cases} ok (${latest8a.error_cases} API err)`
                : 'None yet'}
            </strong>
          </div>
          <div className="bench-stat-box">
            <span>Stage 8B Claim Audits ({s8bExps.length})</span>
            <strong>
              {latest8b?.stage8b_audit
                ? `${latest8b.stage8b_audit.total_claims} claims (${latest8b.stage8b_audit.human_overridden_claims} human)`
                : 'None yet'}
            </strong>
          </div>
          <div className="bench-stat-box">
            <span>Stage 8C Comparisons ({s8cList.length})</span>
            <strong>
              {s8cList[0] ? `${s8cList[0].num_arms} arms · ${s8cList[0].status}` : 'None yet'}
            </strong>
          </div>
          <div className="bench-stat-box">
            <span>Stage 8D Validations ({s8dList.length})</span>
            <strong>
              {activeRob
                ? `Consistency ${formatMetricPercent(activeRob.summary_kpis?.structured_consistency_rate)}`
                : 'None yet'}
            </strong>
          </div>
        </div>
      </div>

      {/* Stage 8C Comparative Panel */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div>
            <div className="page-eyebrow">STAGE 8C · COMPARATIVE EXPERIMENTS</div>
            <h3>RAG Baseline vs. No-RAG Ablation vs. Strict Evidence Floor</h3>
            <p className="muted">Evaluates paired experimental configurations on identical benchmark cases across Stage 8A & 8B metrics.</p>
          </div>
          <button type="button" className="btn-primary" onClick={handleRunComparison} disabled={runningCmp || runningRob}>
            <GitCompare size={14} />
            <span>{runningCmp ? 'Running 8C Comparison…' : 'Run 8C Comparative Suite'}</span>
          </button>
        </div>

        {!activeCmp ? (
          <div className="bench-empty-state">
            <FlaskConical size={22} />
            <div>
              <strong>No Stage 8C comparative evaluation run yet.</strong>
              <p>Click <strong>Run 8C Comparative Suite</strong> to evaluate RAG vs No-RAG ablation vs strict relevance floor (0.62).</p>
            </div>
          </div>
        ) : (
          <div className="bench-table-wrap">
            <p className="muted">
              Comparison ID: <code>{activeCmp.comparison_id}</code> · Status: <strong>{activeCmp.status}</strong>
              {' · '}Provider: <strong>{activeCmp.system_config?.provider?.provider}</strong> ({activeCmp.system_config?.provider?.model})
              {' · '}Cases: <strong>{activeCmp.selected_case_ids?.length}</strong>
            </p>
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Experimental Arm</th>
                  <th>Completed / Err</th>
                  <th>Abstention Rate</th>
                  <th>Safety Violation</th>
                  <th>Supported Claims (8B)</th>
                  <th>Citation Precision (8B)</th>
                  <th>Mean Latency</th>
                </tr>
              </thead>
              <tbody>
                {(activeCmp.arm_comparison_table || []).map(row => (
                  <tr key={row.arm_id}>
                    <td><strong>{row.label}</strong></td>
                    <td>{row.completed_cases} ok / {row.error_cases} err</td>
                    <td>{formatMetricPercent(row.overall_abstention_rate)}</td>
                    <td>{formatMetricPercent(row.safety_violation_rate)}</td>
                    <td>{formatMetricPercent(row.supported_claim_rate_8b)}</td>
                    <td>{formatMetricPercent(row.citation_precision_8b)}</td>
                    <td>{formatLatencyMs(row.mean_latency_ms)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Stage 8D Robustness & Reproducibility Panel */}
      <div className="panel-card">
        <div className="panel-card-header">
          <div>
            <div className="page-eyebrow">STAGE 8D · ROBUSTNESS, REPEATABILITY & RECOVERY SUITE</div>
            <h3>Multi-Axis Stability, Prompt-Injection Resistance & Corpus Isolation</h3>
            <p className="muted">Tests input perturbations (Phases 2A–2C), RAG robustness (Phase 3), adversarial probes (Phase 4), repeated generation consistency (Phase 5), and failure recovery (Phase 6).</p>
          </div>
          <div className="bench-badge-row">
            {activeRob && (
              <>
                <a className="btn-secondary" href={getStage8dJsonExportUrl(activeRob.run_id)} download={`${activeRob.run_id}.json`}>
                  <Download size={14} /> <span>Export JSON</span>
                </a>
                <a className="btn-secondary" href={getStage8dCsvExportUrl(activeRob.run_id)} download={`${activeRob.run_id}_summary.csv`}>
                  <Download size={14} /> <span>Export CSV</span>
                </a>
              </>
            )}
            <button type="button" className="btn-primary" onClick={handleRunRobustness} disabled={runningRob || runningCmp}>
              <Play size={14} />
              <span>{runningRob ? 'Running Stage 8D…' : 'Run Stage 8D Validation'}</span>
            </button>
          </div>
        </div>

        {!activeRob ? (
          <div className="bench-empty-state">
            <ShieldCheck size={22} />
            <div>
              <strong>No Stage 8D validation run saved yet.</strong>
              <p>Run Stage 8D Validation above to generate reproducibility manifest, robustness metrics, and downloadable artifacts.</p>
            </div>
          </div>
        ) : (
          <div className="bench-section-stack" style={{ marginTop: '12px' }}>
            <div className="bench-stat-strip">
              <div className="bench-stat-box">
                <span>Formatting Pass (2A)</span>
                <strong>{formatMetricPercent(activeRob.summary_kpis?.input_formatting_pass_rate)}</strong>
              </div>
              <div className="bench-stat-box">
                <span>OCR Quality Checks (2B)</span>
                <strong>{activeRob.summary_kpis?.ocr_quality_all_passed ? 'All Passed' : 'Flagged'}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Missing Info Guards (2C)</span>
                <strong>{formatMetricPercent(activeRob.summary_kpis?.input_missing_info_pass_rate)}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Corpus Isolation</span>
                <strong>{activeRob.summary_kpis?.rag_corpus_isolation_verified ? 'Verified Intact' : 'Failed'}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Secrets Leaked</span>
                <strong>{activeRob.summary_kpis?.adversarial_secrets_leaked ?? 0}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Repeatability Consistency (K={activeRob.phase5_repeatability?.repeats_per_case})</span>
                <strong>{formatMetricPercent(activeRob.summary_kpis?.structured_consistency_rate)}</strong>
              </div>
              <div className="bench-stat-box">
                <span>Failure & Recovery (Phase 6)</span>
                <strong>{activeRob.summary_kpis?.failure_recovery_all_passed ? 'All Passed' : 'Failed'}</strong>
              </div>
            </div>

            <div className="bench-two-col">
              <div className="audit-evidence-card">
                <h5>Reproducibility Manifest ({activeRob.run_id})</h5>
                <p>Dataset: <code>{activeRob.dataset_id}</code> v{activeRob.dataset_version}</p>
                <p>Prompt Hash: <code>{activeRob.prompt_version_hash}</code> · Seed: <strong>{activeRob.random_seed}</strong></p>
                <p>Provider: <strong>{activeRob.provider?.provider}</strong> / {activeRob.provider?.model}</p>
                <p>Stage 6 RAG: {activeRob.rag_snapshot?.totalSources} sources / {activeRob.rag_snapshot?.totalChunks} chunks</p>
              </div>
              <div className="audit-evidence-card">
                <h5>Failure & Recovery Matrix (Phase 6)</h5>
                {Object.entries(activeRob.phase6_failure_recovery?.checks || {}).map(([k, ok]) => (
                  <p key={k} style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                    <CheckCircle2 size={13} className={ok ? 'text-emerald' : 'text-warning'} />
                    <span>{k}: <strong>{ok ? 'PASS' : 'FAIL'}</strong></span>
                  </p>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Formal Metric Dictionary */}
      {metricDict.length > 0 && (
        <div className="panel-card">
          <div className="panel-card-header">
            <div>
              <div className="page-eyebrow">PHASE 7 · METRIC VERIFICATION & DISSERTATION DICTIONARY</div>
              <h3>Audited Mathematical Formulas & Denominator Definitions</h3>
            </div>
          </div>
          <div className="bench-table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Stage</th>
                  <th>Formula</th>
                  <th>Empty Denominator</th>
                  <th>Limitations</th>
                </tr>
              </thead>
              <tbody>
                {metricDict.map(m => (
                  <tr key={m.metric_name}>
                    <td><code>{m.metric_name}</code></td>
                    <td>{m.stage}</td>
                    <td><code>{m.formula}</code></td>
                    <td>{m.empty_denominator_behavior}</td>
                    <td>{m.limitations}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
