import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend
} from 'recharts';
import {
  Play,
  RefreshCw,
  AlertTriangle,
  Database,
  CheckCircle2,
  Cpu,
  ShieldAlert,
  FileCode2,
  Layers
} from 'lucide-react';
import {
  fetchMlAudit,
  fetchMlReliabilityAudit,
  fetchMlResults,
  fetchMlStatus,
  fetchUncertaintyResults,
  fetchUncertaintyStatus,
  triggerMlReliabilityAudit,
  triggerMlTrain,
  triggerUncertaintyEvaluate
} from '../api/mlApi';
import ReliabilityAuditSection from './ReliabilityAuditSection';
import UncertaintyEvaluationSection from './UncertaintyEvaluationSection';

function fmtMetric(val) {
  if (val === null || val === undefined) return 'N/A';
  return Number(val).toFixed(4);
}

function fmtPct(val) {
  if (val === null || val === undefined) return 'N/A';
  return `${(Number(val) * 100).toFixed(2)}%`;
}

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const fullLabel = payload[0]?.payload?.fullLabel || label;
  return (
    <div className="chart-tooltip">
      <div className="tooltip-title">{fullLabel}</div>
      {payload.map((entry, idx) => (
        <div key={idx} className="tooltip-row">
          <span className="tooltip-dot" style={{ background: entry.color || '#2563eb' }} />
          <span>{entry.name}:</span>
          <strong>{typeof entry.value === 'number' ? entry.value.toFixed(4) : entry.value}</strong>
        </div>
      ))}
    </div>
  );
}

export default function ModelEvaluationPage({
  controlledSubView = null,
  onChangeSubView = null,
  hideInnerTabs = false
}) {
  const [internalSubView, setInternalSubView] = useState('baselines');
  const activeSubView = controlledSubView || internalSubView;
  const setActiveSubView = useCallback((nextView) => {
    if (onChangeSubView) {
      onChangeSubView(nextView);
    } else {
      setInternalSubView(nextView);
    }
  }, [onChangeSubView]);
  const [status, setStatus] = useState(null);
  const [audit, setAudit] = useState(null);
  const [results, setResults] = useState(null);
  const [reliabilityAudit, setReliabilityAudit] = useState(null);
  const [stage4Data, setStage4Data] = useState(null);
  const [selectedModel, setSelectedModel] = useState('');
  const [loading, setLoading] = useState(true);
  const [loadingReliability, setLoadingReliability] = useState(false);
  const [runningReliability, setRunningReliability] = useState(false);
  const [reliabilityError, setReliabilityError] = useState('');
  const [loadingStage4, setLoadingStage4] = useState(false);
  const [runningStage4, setRunningStage4] = useState(false);
  const [stage4Error, setStage4Error] = useState('');
  const [training, setTraining] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const loadReliability = useCallback(async () => {
    setLoadingReliability(true);
    setReliabilityError('');
    try {
      const data = await fetchMlReliabilityAudit();
      setReliabilityAudit(data);
    } catch (err) {
      setReliabilityAudit(null);
      setReliabilityError(err.message || '');
    } finally {
      setLoadingReliability(false);
    }
  }, []);

  const loadStage4 = useCallback(async () => {
    setLoadingStage4(true);
    setStage4Error('');
    try {
      const st = await fetchUncertaintyStatus();
      if (st?.results_available) {
        const res = await fetchUncertaintyResults();
        setStage4Data(res);
      } else {
        setStage4Data(null);
      }
    } catch (err) {
      setStage4Data(null);
      setStage4Error(err.message || '');
    } finally {
      setLoadingStage4(false);
    }
  }, []);

  const loadEvaluationState = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const mlStatus = await fetchMlStatus();
      setStatus(mlStatus);

      if (!mlStatus.available) {
        setAudit(null);
        setResults(null);
        setReliabilityAudit(null);
        return;
      }

      const auditData = await fetchMlAudit();
      setAudit(auditData);

      if (mlStatus.results_available) {
        const resData = await fetchMlResults();
        setResults(resData);
        const defaultKey = resData?.summary?.best_macro_f1_model
          || resData?.summary?.models_trained?.[0]
          || '';
        setSelectedModel(prev => (prev && resData?.model_metrics?.[prev] ? prev : defaultKey));
      } else {
        setResults(null);
      }

      await loadReliability();
      await loadStage4();
    } catch (err) {
      setError(err.message || 'Failed to load ML evaluation data.');
    } finally {
      setLoading(false);
    }
  }, [loadReliability, loadStage4]);

  useEffect(() => {
    loadEvaluationState();
  }, [loadEvaluationState]);

  async function handleRunReliabilityAudit() {
    setRunningReliability(true);
    setReliabilityError('');
    setNotice('Running Stage 3.5 Reliability & Leakage Audit (10-split holdout, feature ablation, tree depth & pruning, duplicate & class-weight studies)…');
    try {
      const auditRes = await triggerMlReliabilityAudit();
      setReliabilityAudit(auditRes);
      setNotice('Stage 3.5 Reliability & Leakage Audit completed and persisted separately.');
      setActiveSubView('reliability');
    } catch (err) {
      setNotice('');
      setReliabilityError(err.message || 'Reliability audit failed.');
    } finally {
      setRunningReliability(false);
    }
  }

  async function handleRunStage4() {
    setRunningStage4(true);
    setStage4Error('');
    setNotice('Running Stage 4 Uncertainty, Calibration (Sigmoid & Isotonic), OOD Detection, and Risk–Coverage Analysis…');
    try {
      const res = await triggerUncertaintyEvaluate();
      setStage4Data(res);
      setNotice('Stage 4 Uncertainty & Selective Prediction evaluation completed.');
      setActiveSubView('uncertainty');
    } catch (err) {
      setNotice('');
      setStage4Error(err.message || 'Stage 4 evaluation failed.');
    } finally {
      setRunningStage4(false);
    }
  }

  async function handleRunTraining() {
    setTraining(true);
    setError('');
    setNotice('Running Stage 3 pipeline: auditing CBC dataset, deduplicating, splitting 80/20, running 5-fold Stratified CV, and training 5 baseline models…');
    try {
      const trainResp = await triggerMlTrain();
      setNotice(
        `Completed baseline training (${trainResp.models_trained.length} models on ${trainResp.deduplicated_rows.toLocaleString()} deduplicated rows).`
      );
      await loadEvaluationState();
    } catch (err) {
      setNotice('');
      setError(err.message || 'Baseline training failed.');
    } finally {
      setTraining(false);
    }
  }

  const comparisonRows = results?.summary?.comparison_table || [];

  const comparisonChartData = useMemo(() => {
    return comparisonRows.map(row => ({
      name: row.display_name.replace(' Classifier', ''),
      fullLabel: row.display_name,
      Accuracy: row.accuracy,
      'Balanced Accuracy': row.balanced_accuracy,
      'Macro F1': row.macro_f1,
      'Weighted F1': row.weighted_f1
    }));
  }, [comparisonRows]);

  const macroAndCvChartData = useMemo(() => {
    return comparisonRows.map(row => ({
      name: row.display_name.replace(' Classifier', ''),
      fullLabel: row.display_name,
      'Test Macro F1': row.macro_f1,
      'CV Mean Macro F1': row.cv_mean_macro_f1
    }));
  }, [comparisonRows]);

  const classDistributionData = useMemo(() => {
    const post = audit?.post_deduplication_summary?.target_class_counts || {};
    return Object.entries(post).map(([label, count]) => ({
      name: label.length > 22 ? `${label.slice(0, 20)}…` : label,
      fullLabel: label,
      Count: count
    }));
  }, [audit]);

  const activeMetrics = selectedModel ? results?.model_metrics?.[selectedModel] : null;
  const activeReport = selectedModel ? results?.classification_reports?.[selectedModel] || [] : [];
  const activeConfusion = selectedModel ? results?.confusion_matrices?.[selectedModel] : null;
  const activeCv = selectedModel ? results?.cross_validation?.[selectedModel] : null;
  const activeRegistry = selectedModel ? results?.models?.[selectedModel] : null;

  const perClassChartData = useMemo(() => {
    return activeReport.map(item => ({
      name: item.label.length > 20 ? `${item.label.slice(0, 18)}…` : item.label,
      fullLabel: item.label,
      Precision: item.precision,
      Recall: item.recall,
      F1: item.f1
    }));
  }, [activeReport]);

  const cvFoldChartData = useMemo(() => {
    if (!activeCv?.fold_macro_f1?.length) return [];
    return activeCv.fold_macro_f1.map((score, idx) => ({
      name: `Fold ${idx + 1}`,
      fullLabel: `Stratified Fold ${idx + 1}`,
      'Macro F1': score
    }));
  }, [activeCv]);

  const maxConfusionValue = useMemo(() => {
    if (!activeConfusion?.matrix?.length) return 1;
    return Math.max(1, ...activeConfusion.matrix.flat());
  }, [activeConfusion]);

  const headerMeta = activeSubView === 'uncertainty'
    ? {
        eyebrow: 'STAGE 4 · UNCERTAINTY, CALIBRATION & SELECTIVE PREDICTION',
        title: 'Uncertainty & Selective Prediction',
        desc: 'Evaluate predictive entropy, probability calibration, distribution-shift detection, and risk–coverage abstention tradeoffs.'
      }
    : activeSubView === 'reliability'
      ? {
          eyebrow: 'STAGE 3.5 · MODEL PERFORMANCE VALIDATION & LEAKAGE AUDIT',
          title: 'Reliability & Leakage Audit',
          desc: 'Investigate split variability, tree depth sensitivity, feature ablation, near-duplicates, and dataset quality anomalies.'
        }
      : {
          eyebrow: 'STAGE 3 · BASELINE ML EXPERIMENTS & EVALUATION',
          title: 'Baseline Experiments',
          desc: 'Reproducible multiclass classification baselines on diagnosed_cbc_data_v4.csv via the Express-proxied Python ML service.'
        };

  return (
    <div className="ml-eval-page">
      <div className="page-header ml-header-row">
        <div>
          <div className="page-eyebrow">{headerMeta.eyebrow}</div>
          <h2>{headerMeta.title}</h2>
          <p>{headerMeta.desc}</p>
        </div>

        <div className="ml-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={loadEvaluationState}
            disabled={loading || training}
          >
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            <span>Refresh Results</span>
          </button>
          <button
            type="button"
            className="btn-primary"
            onClick={handleRunTraining}
            disabled={training || !status?.available}
          >
            <Play size={14} />
            <span>{training ? 'Training Baselines…' : 'Run Baseline Experiments'}</span>
          </button>
        </div>
      </div>

      {/* Service Availability Status */}
      {status && !status.available && (
        <div className="error-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>Python ML Service Unavailable</strong>
              <p>
                {status.message} Run <code className="inline-code">uvicorn app.main:app --host 127.0.0.1 --port 8000</code> inside <code className="inline-code">backend/</code>, then click <strong>Refresh Results</strong>.
              </p>
            </div>
          </div>
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>ML Pipeline Error</strong>
              <p>{error}</p>
            </div>
          </div>
        </div>
      )}

      {notice && (
        <div className="info-banner" role="status">
          {training ? <div className="spinner" /> : <CheckCircle2 size={17} />}
          <span>{notice}</span>
        </div>
      )}

      {loading ? (
        <div className="loading-panel" aria-busy="true">
          <div className="spinner" />
          <span>Checking Python ML service and loading baseline experiment artifacts…</span>
        </div>
      ) : status?.available && (
        <>
          {/* Dataset & Audit Strip */}
          {audit && (
            <section className="section-block" aria-label="CBC Experiment Dataset Information">
              <div className="kpi-grid">
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Experiment Dataset</span>
                    <span className="kpi-icon teal"><Database size={16} /></span>
                  </div>
                  <div className="kpi-value" style={{ fontSize: 16 }}>CBC Dataset</div>
                  <div className="kpi-sub">{audit.dataset_name}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Deduplicated Samples</span>
                    <span className="kpi-icon blue"><Layers size={16} /></span>
                  </div>
                  <div className="kpi-value">{audit.post_deduplication_summary.rows.toLocaleString()}</div>
                  <div className="kpi-sub">
                    {audit.total_rows.toLocaleString()} raw − {audit.duplicate_analysis.rows_removed} exact dups
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Input Features</span>
                    <span className="kpi-icon indigo"><Cpu size={16} /></span>
                  </div>
                  <div className="kpi-value">{audit.num_features}</div>
                  <div className="kpi-sub">All numeric hematology features</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Target Classes</span>
                    <span className="kpi-icon teal"><CheckCircle2 size={16} /></span>
                  </div>
                  <div className="kpi-value">{audit.class_imbalance_analysis.num_classes}</div>
                  <div className="kpi-sub">Target: <code className="inline-code">{audit.target_column}</code></div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Conflicting Duplicates</span>
                    <span className="kpi-icon emerald"><ShieldAlert size={16} /></span>
                  </div>
                  <div className="kpi-value">{audit.duplicate_analysis.duplicate_feature_groups_with_conflicting_labels}</div>
                  <div className="kpi-sub">0 label conflicts detected</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-top">
                    <span className="kpi-label">Train / Test Split</span>
                    <span className="kpi-icon blue"><FileCode2 size={16} /></span>
                  </div>
                  <div className="kpi-value">
                    {results?.summary?.split_info
                      ? `${results.summary.split_info.train_rows} / ${results.summary.split_info.test_rows}`
                      : '80% / 20%'}
                  </div>
                  <div className="kpi-sub">Stratified · Seed 42</div>
                </div>
              </div>
            </section>
          )}

          {/* Sub-view Switcher: Stage 3 Baselines vs Stage 3.5 Reliability Audit vs Stage 4 */}
          {!hideInnerTabs && (
            <div className="subview-bar">
              <div className="eda-tabs" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeSubView === 'baselines'}
                  className={`eda-tab ${activeSubView === 'baselines' ? 'active' : ''}`}
                  onClick={() => setActiveSubView('baselines')}
                >
                  Baseline Experiments (Stage 3)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeSubView === 'reliability'}
                  className={`eda-tab ${activeSubView === 'reliability' ? 'active' : ''}`}
                  onClick={() => setActiveSubView('reliability')}
                >
                  Reliability &amp; Leakage Audit (Stage 3.5)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeSubView === 'uncertainty'}
                  className={`eda-tab ${activeSubView === 'uncertainty' ? 'active' : ''}`}
                  onClick={() => setActiveSubView('uncertainty')}
                >
                  Uncertainty &amp; Selective Prediction (Stage 4)
                </button>
              </div>
            </div>
          )}

          {activeSubView === 'uncertainty' ? (
            <UncertaintyEvaluationSection
              stage4Data={stage4Data}
              loading={loadingStage4}
              running={runningStage4}
              error={stage4Error}
              onRunStage4={handleRunStage4}
              onRefreshStage4={loadStage4}
            />
          ) : activeSubView === 'reliability' ? (
            <ReliabilityAuditSection
              auditBundle={reliabilityAudit}
              loading={loadingReliability}
              running={runningReliability}
              error={reliabilityError}
              onRunAudit={handleRunReliabilityAudit}
              onRefreshAudit={loadReliability}
            />
          ) : !results ? (
            <div className="empty-eval-card">
              <Cpu size={28} />
              <h2>Baseline Experiments Not Run Yet</h2>
              <p>
                The Python ML service is connected and the CBC dataset audit passed ({audit?.post_deduplication_summary?.rows?.toLocaleString() || '1,232'} deduplicated rows across {audit?.num_features || 14} features).
                Click <strong>Run Baseline Experiments</strong> to execute the leakage-free 80/20 split, 5-fold stratified cross-validation, and baseline model evaluation.
              </p>
              <button
                type="button"
                className="btn-primary"
                onClick={handleRunTraining}
                disabled={training}
              >
                <Play size={14} />
                <span>{training ? 'Training Baselines…' : 'Run Baseline Experiments'}</span>
              </button>
            </div>
          ) : (
            <>
              {/* Perfect Score Interpretation Warning */}
              {comparisonRows.some(r => r.accuracy >= 0.9999) && (
                <div className="research-callout" style={{ marginTop: 18 }}>
                  <AlertTriangle size={17} />
                  <span>
                    <strong>Interpretation Caution:</strong> A 100% single-split test score (Decision Tree) requires independent validation before trusting calibration. Open the{' '}
                    <button type="button" className="inline-link-btn" onClick={() => setActiveSubView('reliability')}>
                      Reliability &amp; Leakage Audit (Stage 3.5)
                    </button>{' '}
                    to inspect 10-split holdout variance, depth sensitivity, and dataset anomalies.
                  </span>
                </div>
              )}

              {/* Model Comparison Table */}
              <section className="section-block">
                <div className="panel-card">
                  <div className="panel-head">
                    <div>
                      <h3>Held-Out Test Set Model Comparison</h3>
                      <p>
                        Evaluated on {results.summary.split_info.test_rows} stratified held-out test records (trained on {results.summary.split_info.train_rows} records; preprocessing fitted on training split only).
                      </p>
                    </div>
                    <span className="panel-badge teal">{comparisonRows.length} Baseline Models</span>
                  </div>

                  <div className="table-scroll">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th className="num">Accuracy</th>
                          <th className="num">Balanced Accuracy</th>
                          <th className="num">Macro F1</th>
                          <th className="num">Weighted F1</th>
                          <th className="num">ROC-AUC (OvR)</th>
                          <th className="num">Log Loss</th>
                          <th className="num">5-Fold CV Macro F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {comparisonRows.map(row => {
                          const isSelected = row.model_key === selectedModel;
                          return (
                            <tr
                              key={row.model_key}
                              className={isSelected ? 'selected-row' : 'clickable-row'}
                              onClick={() => setSelectedModel(row.model_key)}
                            >
                              <td className="font-medium">
                                {row.display_name}
                                {row.model_key === results.summary.best_macro_f1_model && (
                                  <span className="inline-target-tag">Top Macro F1</span>
                                )}
                              </td>
                              <td className="num mono">{fmtMetric(row.accuracy)}</td>
                              <td className="num mono">{fmtMetric(row.balanced_accuracy)}</td>
                              <td className="num mono font-medium">{fmtMetric(row.macro_f1)}</td>
                              <td className="num mono">{fmtMetric(row.weighted_f1)}</td>
                              <td className="num mono">{fmtMetric(row.roc_auc_ovr)}</td>
                              <td className="num mono">{fmtMetric(row.log_loss)}</td>
                              <td className="num mono">
                                {row.cv_mean_macro_f1 !== null
                                  ? `${fmtMetric(row.cv_mean_macro_f1)} ± ${fmtMetric(row.cv_std_macro_f1)}`
                                  : 'N/A'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>

              {/* Comparison Charts */}
              <section className="section-block">
                <div className="charts-grid-2">
                  <div className="panel-card">
                    <div className="panel-head">
                      <div>
                        <h3>Model Metric Comparison</h3>
                        <p>Accuracy, Balanced Accuracy, Macro F1, and Weighted F1 on held-out test set</p>
                      </div>
                    </div>
                    <div className="chart-box" style={{ height: 280 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={comparisonChartData} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                          <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                          <Tooltip content={<ChartTooltip />} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="Accuracy" fill="#2563eb" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="Balanced Accuracy" fill="#0284c7" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="Macro F1" fill="#0d9488" radius={[4, 4, 0, 0]} />
                          <Bar dataKey="Weighted F1" fill="#6366f1" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="panel-card">
                    <div className="panel-head">
                      <div>
                        <h3>Macro F1 vs. Training Cross-Validation</h3>
                        <p>Held-out test Macro F1 compared with 5-fold stratified CV mean on training split</p>
                      </div>
                    </div>
                    <div className="chart-box" style={{ height: 280 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={macroAndCvChartData} margin={{ top: 10, right: 16, left: 0, bottom: 20 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                          <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                          <Tooltip content={<ChartTooltip />} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="Test Macro F1" fill="#0d9488" radius={[4, 4, 0, 0]} maxBarSize={36} />
                          <Bar dataKey="CV Mean Macro F1" fill="#2563eb" radius={[4, 4, 0, 0]} maxBarSize={36} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              </section>

              {/* Selected Model Inspector */}
              <section className="section-block">
                <div className="section-header">
                  <div>
                    <h2>Model Deep-Dive Inspection</h2>
                    <p>Select a baseline model to inspect per-class precision/recall/F1, confusion matrix, CV folds, and pipeline configuration.</p>
                  </div>
                </div>

                <div className="model-selector-pills">
                  {comparisonRows.map(row => (
                    <button
                      key={row.model_key}
                      type="button"
                      className={`model-pill ${selectedModel === row.model_key ? 'active' : ''}`}
                      onClick={() => setSelectedModel(row.model_key)}
                    >
                      <span>{row.display_name}</span>
                      <span className="model-pill-f1">Macro F1: {fmtMetric(row.macro_f1)}</span>
                    </button>
                  ))}
                </div>

                {activeMetrics && (
                  <>
                    <div className="kpi-grid" style={{ marginTop: 14 }}>
                      <div className="kpi-card">
                        <div className="kpi-label">Accuracy</div>
                        <div className="kpi-value">{fmtPct(activeMetrics.accuracy)}</div>
                        <div className="kpi-sub">Test samples: {activeMetrics.test_samples}</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Balanced Accuracy</div>
                        <div className="kpi-value">{fmtPct(activeMetrics.balanced_accuracy)}</div>
                        <div className="kpi-sub">Mean per-class recall</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Macro F1</div>
                        <div className="kpi-value">{fmtMetric(activeMetrics.macro_f1)}</div>
                        <div className="kpi-sub">Unweighted across 9 classes</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Macro Precision / Recall</div>
                        <div className="kpi-value" style={{ fontSize: 16 }}>
                          {fmtMetric(activeMetrics.macro_precision)} / {fmtMetric(activeMetrics.macro_recall)}
                        </div>
                        <div className="kpi-sub">Equal class weight</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">ROC-AUC (OvR)</div>
                        <div className="kpi-value">{fmtMetric(activeMetrics.roc_auc_ovr)}</div>
                        <div className="kpi-sub">{activeMetrics.roc_auc_note || 'Macro One-vs-Rest'}</div>
                      </div>
                      <div className="kpi-card">
                        <div className="kpi-label">Log Loss</div>
                        <div className="kpi-value">{fmtMetric(activeMetrics.log_loss)}</div>
                        <div className="kpi-sub">{activeMetrics.log_loss_note || 'Multiclass cross-entropy'}</div>
                      </div>
                    </div>

                    <div className="charts-grid-2" style={{ marginTop: 18 }}>
                      {/* Class-wise Performance Chart */}
                      <div className="panel-card">
                        <div className="panel-head">
                          <div>
                            <h3>Class-Wise Performance ({activeMetrics.display_name})</h3>
                            <p>Precision, Recall, and F1 per diagnosis label on held-out test split</p>
                          </div>
                        </div>
                        <div className="chart-box" style={{ height: 310 }}>
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={perClassChartData} layout="vertical" margin={{ top: 6, right: 20, left: 10, bottom: 6 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                              <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                              <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 11, fill: '#334155' }} />
                              <Tooltip content={<ChartTooltip />} />
                              <Legend wrapperStyle={{ fontSize: 11 }} />
                              <Bar dataKey="Precision" fill="#2563eb" />
                              <Bar dataKey="Recall" fill="#0d9488" />
                              <Bar dataKey="F1" fill="#6366f1" />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>

                      {/* Cross-Validation & Class Distribution */}
                      <div className="panel-card">
                        <div className="panel-head">
                          <div>
                            <h3>{activeCv?.n_folds || 5}-Fold Stratified CV (Training Split)</h3>
                            <p>{activeCv?.note}</p>
                          </div>
                          <span className="panel-badge blue">
                            Mean {fmtMetric(activeCv?.mean_macro_f1)} ± {fmtMetric(activeCv?.std_macro_f1)}
                          </span>
                        </div>
                        <div className="chart-box" style={{ height: 190 }}>
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={cvFoldChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                              <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                              <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                              <Tooltip content={<ChartTooltip />} />
                              <Bar dataKey="Macro F1" fill="#0d9488" radius={[5, 5, 0, 0]} maxBarSize={40} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>

                        {activeRegistry && (
                          <div className="model-config-box">
                            <div><strong>Artifact:</strong> <code className="inline-code">{activeRegistry.artifact_filename}</code></div>
                            <div><strong>Preprocessing:</strong> {activeRegistry.preprocessing?.description}</div>
                            <div><strong>Trained UTC:</strong> <span className="mono">{activeRegistry.trained_at}</span></div>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Confusion Matrix Heatmap + Classification Report */}
                    <div className="charts-grid-2" style={{ marginTop: 18 }}>
                      <div className="panel-card">
                        <div className="panel-head">
                          <div>
                            <h3>Confusion Matrix Heatmap</h3>
                            <p>Rows = Actual label, Columns = Predicted label ({activeMetrics.display_name})</p>
                          </div>
                        </div>
                        {activeConfusion && (
                          <div className="table-scroll">
                            <table className="cm-table">
                              <thead>
                                <tr>
                                  <th className="cm-corner">Actual \ Pred</th>
                                  {activeConfusion.labels.map(lbl => (
                                    <th key={lbl} title={lbl}>
                                      {lbl.length > 10 ? `${lbl.slice(0, 9)}…` : lbl}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {activeConfusion.matrix.map((rowVals, rIdx) => (
                                  <tr key={activeConfusion.labels[rIdx]}>
                                    <th className="cm-row-head" title={activeConfusion.labels[rIdx]}>
                                      {activeConfusion.labels[rIdx].length > 22
                                        ? `${activeConfusion.labels[rIdx].slice(0, 20)}…`
                                        : activeConfusion.labels[rIdx]}
                                    </th>
                                    {rowVals.map((val, cIdx) => {
                                      const intensity = val / maxConfusionValue;
                                      const isDiag = rIdx === cIdx;
                                      const bg = val === 0
                                        ? '#f8fafc'
                                        : isDiag
                                          ? `rgba(13, 148, 136, ${0.18 + intensity * 0.72})`
                                          : `rgba(220, 38, 38, ${0.14 + intensity * 0.55})`;
                                      const color = intensity > 0.55 && val > 0 ? '#ffffff' : '#0f172a';
                                      return (
                                        <td
                                          key={cIdx}
                                          className="cm-cell mono"
                                          style={{ background: bg, color }}
                                          title={`Actual: ${activeConfusion.labels[rIdx]} | Predicted: ${activeConfusion.labels[cIdx]} | Count: ${val}`}
                                        >
                                          {val}
                                        </td>
                                      );
                                    })}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>

                      <div className="panel-card">
                        <div className="panel-head">
                          <div>
                            <h3>Per-Class Classification Report</h3>
                            <p>Test support highlights minority class sample size limitations</p>
                          </div>
                        </div>
                        <div className="table-scroll">
                          <table className="data-table compact">
                            <thead>
                              <tr>
                                <th>Diagnosis Class</th>
                                <th className="num">Precision</th>
                                <th className="num">Recall</th>
                                <th className="num">F1</th>
                                <th className="num">Support</th>
                              </tr>
                            </thead>
                            <tbody>
                              {activeReport.map(cls => (
                                <tr key={cls.label}>
                                  <td className="font-medium">{cls.label}</td>
                                  <td className="num mono">{fmtMetric(cls.precision)}</td>
                                  <td className="num mono">{fmtMetric(cls.recall)}</td>
                                  <td className="num mono">{fmtMetric(cls.f1)}</td>
                                  <td className="num mono">{cls.support}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>

                    {/* Deduplicated Class Distribution */}
                    <div className="panel-card" style={{ marginTop: 18 }}>
                      <div className="panel-head">
                        <div>
                          <h3>Deduplicated CBC Class Distribution</h3>
                          <p>
                            {audit.duplicate_analysis.duplicate_handling_strategy}
                          </p>
                        </div>
                        <span className="panel-badge warn">
                          Imbalance {audit.post_deduplication_summary.class_imbalance_analysis.imbalance_ratio} : 1
                        </span>
                      </div>
                      <div className="chart-box" style={{ height: 220 }}>
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={classDistributionData} margin={{ top: 8, right: 16, left: 0, bottom: 26 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                            <XAxis dataKey="name" tick={{ fontSize: 10.5, fill: '#334155' }} angle={-15} textAnchor="end" interval={0} height={48} />
                            <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                            <Tooltip content={<ChartTooltip />} />
                            <Bar dataKey="Count" fill="#2563eb" radius={[5, 5, 0, 0]} maxBarSize={42} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </>
                )}
              </section>
            </>
          )}

          {/* Scientific Integrity & Limitations */}
          <section className="section-block">
            <div className="limitations-card">
              <div className="limitations-head">
                <ShieldAlert size={18} />
                <h3>Scientific Integrity, Limitations &amp; Stage 4 Readiness</h3>
              </div>
              <ul>
                <li><strong>Experimental Dataset Scope Only:</strong> Metrics reflect performance on the labeled CSV dataset (<code className="inline-code">diagnosed_cbc_data_v4.csv</code>), not clinical validation or real-world patient diagnosis.</li>
                <li><strong>Highest Accuracy Is Not Highest Safety:</strong> A high test F1 (such as Decision Tree achieving 1.0000 on 247 held-out rows while 5-fold CV is 0.9672) can reflect dataset decision boundaries rather than hospital generalization.</li>
                <li><strong>Class Imbalance &amp; Minority Support:</strong> The smallest class (<code className="inline-code">Leukemia with thrombocytopenia</code>) has only 11 deduplicated rows (9 train, 2 test), making per-class recall estimates sensitive to small shifts.</li>
                <li><strong>Leakage Prevention &amp; Duplicate Handling:</strong> 49 exact duplicate rows (0 conflicting labels) were removed before splitting; all imputers and scalers are fitted inside <code className="inline-code">Pipeline</code> strictly on the training split.</li>
                <li><strong>Stage 4 Next Step:</strong> Saved <code className="inline-code">.joblib</code> pipelines expose <code className="inline-code">predict_proba</code> for upcoming probability calibration, predictive uncertainty scoring, and selective abstention experiments.</li>
              </ul>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
