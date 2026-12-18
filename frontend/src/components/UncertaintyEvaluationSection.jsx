import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend
} from 'recharts';
import {
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  Sliders,
  Activity,
  CheckCircle2,
  XCircle
} from 'lucide-react';
import { predictWithUncertainty } from '../api/mlApi';

const SAMPLE_PRESETS = {
  typical_healthy: {
    label: 'Typical Healthy Profile (Dataset-like)',
    features: {
      WBC: 6.8, LYMp: 32.0, NEUTp: 58.0, LYMn: 2.2, NEUTn: 3.9,
      RBC: 4.85, HGB: 14.2, HCT: 42.5, MCV: 87.6, MCH: 29.3,
      MCHC: 33.4, PLT: 245, PDW: 12.1, PCT: 0.24
    }
  },
  ambiguous_anemia: {
    label: 'Borderline Microcytic / Low-Margin Profile',
    features: {
      WBC: 7.4, LYMp: 29.5, NEUTp: 61.0, LYMn: 2.1, NEUTn: 4.5,
      RBC: 4.15, HGB: 10.6, HCT: 33.2, MCV: 79.8, MCH: 25.5,
      MCHC: 31.9, PLT: 195, PDW: 13.0, PCT: 0.21
    }
  },
  corrupted_negative: {
    label: 'Out-of-Range / Corrupted Lab Values (Negative HGB & MCV)',
    features: {
      WBC: 8.2, LYMp: 30.0, NEUTp: 60.0, LYMn: 2.4, NEUTn: 4.9,
      RBC: 4.2, HGB: -10.0, HCT: 35.0, MCV: -79.3, MCH: 26.0,
      MCHC: 32.0, PLT: 210, PDW: 12.5, PCT: 0.22
    }
  },
  extreme_ood: {
    label: 'Distribution-Shifted / Extreme OOD Input',
    features: {
      WBC: 145.0, LYMp: 82.0, NEUTp: 12.0, LYMn: 19.0, NEUTn: 2.5,
      RBC: 2.1, HGB: 6.2, HCT: 19.5, MCV: 122.0, MCH: 39.0,
      MCHC: 35.5, PLT: 24.0, PDW: 24.0, PCT: 0.04
    }
  }
};

function fmt(val, digits = 4) {
  if (val === null || val === undefined) return 'N/A';
  return Number(val).toFixed(digits);
}

function Stage4Tooltip({ active, payload, label }) {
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

export default function UncertaintyEvaluationSection({
  stage4Data,
  loading,
  running,
  error,
  onRunStage4,
  onRefreshStage4
}) {
  const [innerTab, setInnerTab] = useState('overview');
  const [selectedModel, setSelectedModel] = useState('random_forest_balanced');
  const [calMethod, setCalMethod] = useState('sigmoid');
  const [rcStrategy, setRcStrategy] = useState('max_confidence');

  // Interactive Selective Prediction Tester state
  const [presetKey, setPresetKey] = useState('typical_healthy');
  const [sampleFeatures, setSampleFeatures] = useState(SAMPLE_PRESETS.typical_healthy.features);
  const [minConf, setMinConf] = useState(0.70);
  const [maxEnt, setMaxEnt] = useState(0.45);
  const [minMargin, setMinMargin] = useState(0.20);
  const [maxOod, setMaxOod] = useState(3.5);
  const [blockSevere, setBlockSevere] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [predictResult, setPredictResult] = useState(null);
  const [predictError, setPredictError] = useState('');

  const summary = stage4Data?.stage4_summary;
  const uncertaintyModels = stage4Data?.uncertainty_metrics?.models || {};
  const calibrationModels = stage4Data?.calibration_results?.models || {};
  const reliabilityDiagrams = stage4Data?.reliability_diagrams_data || {};
  const selectiveResults = stage4Data?.selective_prediction_results;
  const riskCoverageModels = stage4Data?.risk_coverage_results?.models || {};
  const thresholdSelection = stage4Data?.threshold_selection_results;
  const oodResults = stage4Data?.ood_results;
  const perClassUnc = stage4Data?.per_class_uncertainty || {};

  const modelKeys = summary?.evaluated_models || Object.keys(uncertaintyModels);
  const activeKey = uncertaintyModels[selectedModel] ? selectedModel : (modelKeys[0] || '');
  const activeUnc = uncertaintyModels[activeKey];
  const activeCal = calibrationModels[activeKey];
  const activeDiag = reliabilityDiagrams[activeKey];
  const activeRc = riskCoverageModels[activeKey];
  const activePerClass = perClassUnc[activeKey] || [];

  React.useEffect(() => {
    const rec = thresholdSelection?.recommended_thresholds;
    if (rec) {
      if (rec.min_confidence !== undefined) setMinConf(rec.min_confidence);
      if (rec.max_normalized_entropy !== undefined) setMaxEnt(rec.max_normalized_entropy);
      if (rec.min_margin !== undefined) setMinMargin(rec.min_margin);
      if (rec.max_ood_distance !== undefined) setMaxOod(rec.max_ood_distance);
    }
  }, [thresholdSelection]);

  const reliabilityChartData = useMemo(() => {
    if (!activeDiag) return [];
    const bins = activeDiag[calMethod] || activeDiag.uncalibrated || [];
    return bins.map(b => ({
      name: b.bin_label,
      fullLabel: `Confidence Bin ${b.bin_label} (n=${b.count})`,
      'Empirical Accuracy': b.empirical_accuracy,
      'Mean Confidence': b.mean_confidence,
      Perfect: b.midpoint
    }));
  }, [activeDiag, calMethod]);

  const rcChartData = useMemo(() => {
    const curve = activeRc?.[rcStrategy] || [];
    return curve
      .filter(pt => pt.selective_accuracy !== null)
      .map(pt => ({
        name: `${Math.round(pt.coverage * 100)}%`,
        fullLabel: `${pt.threshold_label} (Coverage: ${Math.round(pt.coverage * 100)}%, n=${pt.accepted_count}/${pt.total_samples})`,
        Coverage: pt.coverage,
        'Selective Accuracy': pt.selective_accuracy,
        'Selective Risk': pt.selective_risk,
        'Selective Macro F1': pt.selective_macro_f1
      }));
  }, [activeRc, rcStrategy]);

  function handleApplyPreset(key) {
    setPresetKey(key);
    setSampleFeatures({ ...SAMPLE_PRESETS[key].features });
    setPredictResult(null);
    setPredictError('');
  }

  async function handleRunLivePredict(e) {
    e.preventDefault();
    setPredicting(true);
    setPredictError('');
    try {
      const res = await predictWithUncertainty({
        features: sampleFeatures,
        model_key: activeKey || 'random_forest_balanced',
        calibration_method: calMethod,
        thresholds: {
          min_confidence: Number(minConf),
          max_normalized_entropy: Number(maxEnt),
          min_margin: Number(minMargin),
          max_ood_distance: Number(maxOod),
          block_severe_invalid: blockSevere,
          block_suspicious: false
        }
      });
      setPredictResult(res);
    } catch (err) {
      setPredictError(err.message || 'Prediction check failed.');
    } finally {
      setPredicting(false);
    }
  }

  if (loading) {
    return (
      <div className="loading-panel" aria-busy="true">
        <div className="spinner" />
        <span>Loading Stage 4 uncertainty, calibration, and selective prediction results…</span>
      </div>
    );
  }

  if (!stage4Data) {
    return (
      <div className="empty-eval-card">
        <ShieldAlert size={28} />
        <h2>Stage 4 Uncertainty &amp; Selective Prediction Not Run Yet</h2>
        <p>
          Evaluate predictive entropy, probability calibration (Sigmoid &amp; Isotonic fitted strictly on training data), OOD detection, and risk–coverage abstention tradeoffs without modifying Stage 3 or Stage 3.5 outputs.
        </p>
        {error && <p className="text-amber">{error}</p>}
        <button type="button" className="btn-primary" onClick={onRunStage4} disabled={running}>
          <Play size={14} />
          <span>{running ? 'Running Stage 4 Evaluation…' : 'Run Stage 4 Uncertainty Evaluation'}</span>
        </button>
      </div>
    );
  }

  return (
    <div className="stage4-wrap">
      <div className="audit-toolbar">
        <div className="audit-badge-row">
          <span className="panel-badge teal">Stage 4: Uncertainty &amp; Selective Prediction</span>
          <span className="panel-badge blue">{modelKeys.length} Models · Experimental Non-Clinical Settings</span>
        </div>
        <div className="ml-actions">
          <button type="button" className="btn-secondary" onClick={onRefreshStage4} disabled={running}>
            <RefreshCw size={14} />
            <span>Refresh Stage 4</span>
          </button>
          <button type="button" className="btn-primary" onClick={onRunStage4} disabled={running}>
            <Play size={14} />
            <span>{running ? 'Running Stage 4…' : 'Re-Run Stage 4'}</span>
          </button>
        </div>
      </div>

      {/* Model Selector + Inner Tab Navigation */}
      <div className="stage4-controls-bar">
        <div className="eda-tabs" role="tablist">
          {[
            ['overview', 'Uncertainty Overview'],
            ['calibration', 'Calibration'],
            ['selective', 'Selective Prediction'],
            ['risk-coverage', 'Risk–Coverage'],
            ['ood', 'Input Quality & OOD']
          ].map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={innerTab === id}
              className={`eda-tab ${innerTab === id ? 'active' : ''}`}
              onClick={() => setInnerTab(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="stage4-model-select">
          <label htmlFor="s4-model" className="sr-only">Model</label>
          <select
            id="s4-model"
            className="select-input"
            value={activeKey}
            onChange={e => setSelectedModel(e.target.value)}
          >
            {modelKeys.map(k => (
              <option key={k} value={k}>
                {uncertaintyModels[k]?.display_name || k}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* 1. UNCERTAINTY OVERVIEW TAB */}
      {innerTab === 'overview' && activeUnc && (
        <div className="section-block">
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Test Accuracy</div>
              <div className="kpi-value">{fmt(activeUnc.accuracy)}</div>
              <div className="kpi-sub">n={activeUnc.test_samples} held-out samples</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Mean Confidence (Top-1)</div>
              <div className="kpi-value">{fmt(activeUnc.mean_confidence)}</div>
              <div className="kpi-sub">Median: {fmt(activeUnc.median_confidence)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Mean Norm. Entropy</div>
              <div className="kpi-value">{fmt(activeUnc.mean_normalized_entropy)}</div>
              <div className="kpi-sub">Raw H(p): {fmt(activeUnc.mean_entropy)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Mean Top-2 Margin</div>
              <div className="kpi-value">{fmt(activeUnc.mean_margin)}</div>
              <div className="kpi-sub">Median: {fmt(activeUnc.median_margin)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Correct vs. Wrong Conf.</div>
              <div className="kpi-value" style={{ fontSize: 16 }}>
                {fmt(activeUnc.correct_samples.mean_confidence)} / {fmt(activeUnc.incorrect_samples.mean_confidence)}
              </div>
              <div className="kpi-sub">Wrong count: {activeUnc.incorrect_samples.count}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Ensemble Vote Stability</div>
              <div className="kpi-value">{fmt(activeUnc.ensemble_vote_stability)}</div>
              <div className="kpi-sub">Tree agreement (if ensemble)</div>
            </div>
          </div>

          <div className="research-callout" style={{ marginTop: 16 }}>
            <AlertTriangle size={16} />
            <span>
              <strong>Model Note ({activeUnc.display_name}):</strong> {activeUnc.limitation_note} Model probabilities do not represent clinical certainty of a patient condition.
            </span>
          </div>

          <div className="charts-grid-2" style={{ marginTop: 16 }}>
            <div className="panel-card">
              <div className="panel-head">
                <div>
                  <h3>Confidence Distribution (Top-1 Probability)</h3>
                  <p>Spread of maximum predicted probabilities across {activeUnc.test_samples} test rows</p>
                </div>
              </div>
              <div className="chart-box" style={{ height: 230 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={activeUnc.distributions.confidence} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="range_label" tick={{ fontSize: 10, fill: '#475569' }} angle={-20} textAnchor="end" interval={0} height={42} />
                    <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                    <Tooltip content={<Stage4Tooltip />} />
                    <Bar dataKey="count" name="Samples" fill="#2563eb" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-head">
                <div>
                  <h3>Normalized Entropy &amp; Margin Distributions</h3>
                  <p>Higher entropy / lower margin highlights ambiguous predictions</p>
                </div>
              </div>
              <div className="chart-box" style={{ height: 230 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={activeUnc.distributions.normalized_entropy.map((item, i) => ({
                      range_label: item.range_label,
                      Entropy: item.count,
                      Margin: activeUnc.distributions.margin[i]?.count || 0
                    }))}
                    margin={{ top: 8, right: 12, left: 0, bottom: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="range_label" tick={{ fontSize: 10, fill: '#475569' }} angle={-20} textAnchor="end" interval={0} height={42} />
                    <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                    <Tooltip content={<Stage4Tooltip />} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Entropy" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Margin" fill="#0d9488" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="panel-card" style={{ marginTop: 18 }}>
            <div className="panel-head">
              <div>
                <h3>Per-Class Uncertainty Breakdown ({activeUnc.display_name})</h3>
                <p>Minority classes with small test support show higher uncertainty or recall instability</p>
              </div>
            </div>
            <div className="table-scroll">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Diagnosis Class</th>
                    <th className="num">Test Support</th>
                    <th className="num">Recall</th>
                    <th className="num">Mean Confidence</th>
                    <th className="num">Mean Norm. Entropy</th>
                    <th className="num">Mean Margin</th>
                  </tr>
                </thead>
                <tbody>
                  {activePerClass.map(row => (
                    <tr key={row.class_label}>
                      <td className="font-medium">{row.class_label}</td>
                      <td className="num mono">{row.test_support}</td>
                      <td className="num mono">{fmt(row.recall)}</td>
                      <td className="num mono">{fmt(row.mean_confidence)}</td>
                      <td className="num mono">{fmt(row.mean_normalized_entropy)}</td>
                      <td className="num mono">{fmt(row.mean_margin)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* 2. CALIBRATION TAB */}
      {innerTab === 'calibration' && activeCal && (
        <div className="section-block">
          <div className="panel-card">
            <div className="panel-head wrap-head">
              <div>
                <h3>Probability Calibration Comparison</h3>
                <p>{stage4Data.calibration_results.methodology}</p>
              </div>
              <div className="eda-tabs">
                {['uncalibrated', 'sigmoid', 'isotonic'].map(m => (
                  <button
                    key={m}
                    type="button"
                    className={`eda-tab ${calMethod === m ? 'active' : ''}`}
                    onClick={() => setCalMethod(m)}
                  >
                    {m.charAt(0).toUpperCase() + m.slice(1)}
                  </button>
                ))}
              </div>
            </div>

            <div className="table-scroll">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">Uncal Brier</th>
                    <th className="num">Uncal ECE</th>
                    <th className="num">Uncal LogLoss</th>
                    <th className="num">Sigmoid Brier</th>
                    <th className="num">Sigmoid ECE</th>
                    <th className="num">Sigmoid LogLoss</th>
                    <th className="num">Isotonic Brier</th>
                    <th className="num">Isotonic ECE</th>
                  </tr>
                </thead>
                <tbody>
                  {modelKeys.map(k => {
                    const c = calibrationModels[k];
                    if (!c) return null;
                    return (
                      <tr
                        key={k}
                        className={k === activeKey ? 'selected-row' : 'clickable-row'}
                        onClick={() => setSelectedModel(k)}
                      >
                        <td className="font-medium">{c.display_name}</td>
                        <td className="num mono">{fmt(c.uncalibrated?.multiclass_brier_score)}</td>
                        <td className="num mono">{fmt(c.uncalibrated?.ece)}</td>
                        <td className="num mono">{fmt(c.uncalibrated?.log_loss)}</td>
                        <td className="num mono">{fmt(c.sigmoid?.multiclass_brier_score)}</td>
                        <td className="num mono">{fmt(c.sigmoid?.ece)}</td>
                        <td className="num mono">{fmt(c.sigmoid?.log_loss)}</td>
                        <td className="num mono">{fmt(c.isotonic?.multiclass_brier_score)}</td>
                        <td className="num mono">{fmt(c.isotonic?.ece)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="charts-grid-2" style={{ marginTop: 18 }}>
            <div className="panel-card">
              <div className="panel-head">
                <div>
                  <h3>Reliability Diagram ({activeCal.display_name} · {calMethod})</h3>
                  <p>Empirical accuracy vs. predicted confidence against the ideal diagonal</p>
                </div>
                <span className="panel-badge blue">ECE: {fmt(activeCal[calMethod]?.ece)}</span>
              </div>
              <div className="chart-box" style={{ height: 265 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={reliabilityChartData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="name" tick={{ fontSize: 10.5, fill: '#334155' }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                    <Tooltip content={<Stage4Tooltip />} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="Perfect" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
                    <Line type="monotone" dataKey="Empirical Accuracy" stroke="#0d9488" strokeWidth={2.5} connectNulls />
                    <Line type="monotone" dataKey="Mean Confidence" stroke="#2563eb" strokeWidth={2} connectNulls />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-head">
                <div>
                  <h3>Per-Class OvR Calibration &amp; Sample Sufficiency</h3>
                  <p>Rare classes (&lt;10 test samples) cannot support reliable per-class calibration curves</p>
                </div>
              </div>
              <div className="table-scroll">
                <table className="data-table compact">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th className="num">Support</th>
                      <th className="num">OvR Brier</th>
                      <th className="num">OvR ECE</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(activeCal[calMethod]?.per_class_calibration || []).map(row => (
                      <tr key={row.class_label}>
                        <td className="font-medium">{row.class_label}</td>
                        <td className="num mono">{row.support}</td>
                        <td className="num mono">{fmt(row.ovr_brier_score)}</td>
                        <td className="num mono">{row.sufficient_for_bin_ece ? fmt(row.ovr_ece_5bin) : '—'}</td>
                        <td style={{ fontSize: 11, color: row.sufficient_for_bin_ece ? '#059669' : '#b45309' }}>
                          {row.sufficient_for_bin_ece ? 'Sufficient' : 'Too small (n<10)'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 3. SELECTIVE PREDICTION TAB */}
      {innerTab === 'selective' && selectiveResults && (
        <div className="section-block">
          <div className="panel-card">
            <div className="panel-head">
              <div>
                <h3>Abstention Experiments A–G ({uncertaintyModels[selectiveResults.primary_reference_model]?.display_name})</h3>
                <p>{thresholdSelection?.experimental_notice}</p>
              </div>
              <span className="panel-badge teal">Training-OOF Thresholds</span>
            </div>
            <div className="table-scroll">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Experiment Policy</th>
                    <th className="num">Coverage</th>
                    <th className="num">Accepted</th>
                    <th className="num">Abstained</th>
                    <th className="num">Selective Acc</th>
                    <th className="num">Selective Risk</th>
                    <th className="num">Selective Macro F1</th>
                  </tr>
                </thead>
                <tbody>
                  {selectiveResults.primary_model_experiments.map(exp => (
                    <tr key={exp.policy_id}>
                      <td className="font-medium">{exp.policy_label}</td>
                      <td className="num mono">{fmt(exp.coverage)}</td>
                      <td className="num mono">{exp.accepted_count}</td>
                      <td className="num mono">{exp.abstained_count}</td>
                      <td className="num mono">{fmt(exp.selective_accuracy)}</td>
                      <td className="num mono">{fmt(exp.selective_risk)}</td>
                      <td className="num mono">{fmt(exp.selective_macro_f1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Interactive Live Sample Uncertainty & Abstention Evaluator */}
          <div className="panel-card" style={{ marginTop: 18 }}>
            <div className="panel-head wrap-head">
              <div>
                <h3>Interactive Selective Prediction &amp; Abstention Tester</h3>
                <p>Test experimental acceptance/abstention decisions on preset or custom CBC vectors via <code className="inline-code">POST /api/ml/uncertainty/predict</code>.</p>
              </div>
              <div className="eda-tabs">
                {Object.entries(SAMPLE_PRESETS).map(([k, p]) => (
                  <button
                    key={k}
                    type="button"
                    className={`eda-tab ${presetKey === k ? 'active' : ''}`}
                    onClick={() => handleApplyPreset(k)}
                  >
                    {p.label.split(' (')[0]}
                  </button>
                ))}
              </div>
            </div>

            <form onSubmit={handleRunLivePredict}>
              <div className="threshold-controls-grid">
                <label className="th-field">
                  <span>Min Confidence: <strong>{Number(minConf).toFixed(2)}</strong></span>
                  <input type="range" min="0.3" max="0.98" step="0.02" value={minConf} onChange={e => setMinConf(e.target.value)} />
                </label>
                <label className="th-field">
                  <span>Max Norm. Entropy: <strong>{Number(maxEnt).toFixed(2)}</strong></span>
                  <input type="range" min="0.05" max="0.95" step="0.05" value={maxEnt} onChange={e => setMaxEnt(e.target.value)} />
                </label>
                <label className="th-field">
                  <span>Min Top-2 Margin: <strong>{Number(minMargin).toFixed(2)}</strong></span>
                  <input type="range" min="0.02" max="0.80" step="0.02" value={minMargin} onChange={e => setMinMargin(e.target.value)} />
                </label>
                <label className="th-field">
                  <span>Max 1-NN OOD Dist: <strong>{Number(maxOod).toFixed(2)}</strong></span>
                  <input type="range" min="0.5" max="10.0" step="0.1" value={maxOod} onChange={e => setMaxOod(e.target.value)} />
                </label>
              </div>

              <div className="sample-inputs-grid">
                {Object.keys(SAMPLE_PRESETS.typical_healthy.features).map(col => (
                  <label key={col} className="sample-num-field">
                    <span className="mono">{col}</span>
                    <input
                      type="text"
                      value={sampleFeatures[col] ?? ''}
                      onChange={e => setSampleFeatures(prev => ({ ...prev, [col]: e.target.value }))}
                    />
                  </label>
                ))}
              </div>

              <div className="predict-submit-row">
                <label className="checkbox-inline">
                  <input type="checkbox" checked={blockSevere} onChange={e => setBlockSevere(e.target.checked)} />
                  <span>Block severe out-of-range / invalid values (preserve original input)</span>
                </label>
                <button type="submit" className="btn-primary" disabled={predicting}>
                  <Sliders size={14} />
                  <span>{predicting ? 'Evaluating…' : 'Evaluate Sample Uncertainty'}</span>
                </button>
              </div>
            </form>

            {predictError && <div className="error-banner" style={{ marginTop: 12 }}>{predictError}</div>}

            {predictResult && (
              <div className={`decision-result-box ${predictResult.prediction.accepted ? 'accepted' : 'abstained'}`}>
                <div className="decision-head">
                  {predictResult.prediction.accepted ? <CheckCircle2 size={20} /> : <XCircle size={20} />}
                  <div>
                    <strong>
                      Decision: {predictResult.prediction.decision}
                      {predictResult.prediction.accepted && ` — Model Top Class: ${predictResult.prediction.predicted_class}`}
                    </strong>
                    <p>{predictResult.prediction.message}</p>
                  </div>
                </div>
                <div className="decision-meta-row">
                  <span><strong>Reasons:</strong> {predictResult.prediction.reasons.join(', ')}</span>
                  {predictResult.uncertainty && (
                    <span>
                      <strong>Confidence:</strong> {predictResult.uncertainty.confidence} ·{' '}
                      <strong>Norm. Entropy:</strong> {predictResult.uncertainty.normalized_entropy} ·{' '}
                      <strong>Margin:</strong> {predictResult.uncertainty.margin}
                    </span>
                  )}
                  {predictResult.ood && (
                    <span>
                      <strong>1-NN OOD Distance:</strong> {predictResult.ood.nn_distance} (threshold {predictResult.ood.default_ood_threshold})
                    </span>
                  )}
                </div>
                <div className="safety-micro-note">{predictResult.safety_notice}</div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 4. RISK-COVERAGE TAB */}
      {innerTab === 'risk-coverage' && activeRc && (
        <div className="section-block">
          <div className="panel-card">
            <div className="panel-head wrap-head">
              <div>
                <h3>Risk–Coverage Curve ({activeRc.display_name})</h3>
                <p>Error rate (selective risk) and accuracy among accepted predictions as coverage decreases</p>
              </div>
              <div className="eda-tabs">
                {[
                  ['max_confidence', 'Max Confidence'],
                  ['entropy', 'Entropy'],
                  ['margin', 'Margin'],
                  ['combined', 'Combined Policy'],
                  ['sigmoid_max_confidence', 'Sigmoid Calibrated']
                ].map(([sKey, sLbl]) => (
                  <button
                    key={sKey}
                    type="button"
                    className={`eda-tab ${rcStrategy === sKey ? 'active' : ''}`}
                    onClick={() => setRcStrategy(sKey)}
                  >
                    {sLbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="chart-box" style={{ height: 290 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rcChartData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                  <Tooltip content={<Stage4Tooltip />} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="Selective Accuracy" stroke="#0d9488" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="Selective Macro F1" stroke="#2563eb" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="Selective Risk" stroke="#dc2626" strokeWidth={2.2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="panel-card" style={{ marginTop: 18 }}>
            <div className="panel-head">
              <div>
                <h3>Combined Policy Comparison Across All 7 Models</h3>
                <p>Applying training-selected thresholds without test-set tuning</p>
              </div>
            </div>
            <div className="table-scroll">
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th className="num">Baseline Acc</th>
                    <th className="num">Combined Coverage</th>
                    <th className="num">Accepted / Total</th>
                    <th className="num">Selective Acc</th>
                    <th className="num">Selective Risk</th>
                    <th className="num">Selective Macro F1</th>
                  </tr>
                </thead>
                <tbody>
                  {(selectiveResults?.all_models_combined_comparison || []).map(row => (
                    <tr key={row.model_key}>
                      <td className="font-medium">{row.display_name}</td>
                      <td className="num mono">{fmt(row.baseline_accuracy)}</td>
                      <td className="num mono">{fmt(row.combined_coverage)}</td>
                      <td className="num mono">{row.combined_accepted} / {row.combined_accepted + row.combined_abstained}</td>
                      <td className="num mono">{fmt(row.combined_selective_accuracy)}</td>
                      <td className="num mono">{fmt(row.combined_selective_risk)}</td>
                      <td className="num mono">{fmt(row.combined_selective_macro_f1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* 5. INPUT QUALITY & OOD TAB */}
      {innerTab === 'ood' && oodResults && (
        <div className="section-block">
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Train 1-NN p95 Threshold</div>
              <div className="kpi-value">{oodResults.detector_summary.default_nn_threshold_p95}</div>
              <div className="kpi-sub">Fitted strictly on X_train</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Test Flagged OOD (1-NN)</div>
              <div className="kpi-value">{oodResults.test_ood_summary.nn_flagged_count}</div>
              <div className="kpi-sub">{oodResults.test_ood_summary.nn_flagged_pct}% of test set</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Test Flagged (Mahalanobis)</div>
              <div className="kpi-value">{oodResults.test_ood_summary.mahalanobis_flagged_count}</div>
              <div className="kpi-sub">{oodResults.test_ood_summary.mahalanobis_flagged_pct}% (&gt; p95)</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Test Flagged (Isolation Forest)</div>
              <div className="kpi-value">{oodResults.test_ood_summary.isolation_forest_flagged_count}</div>
              <div className="kpi-sub">{oodResults.test_ood_summary.isolation_forest_flagged_pct}% exploratory</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Train Plausibility Violations</div>
              <div className="kpi-value">{oodResults.train_plausibility.severe_violation_rows}</div>
              <div className="kpi-sub">{oodResults.train_plausibility.severe_violation_pct}% experimental bounds</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Test Plausibility Violations</div>
              <div className="kpi-value">{oodResults.test_plausibility.severe_violation_rows}</div>
              <div className="kpi-sub">{oodResults.test_plausibility.severe_violation_pct}% experimental bounds</div>
            </div>
          </div>

          <div className="panel-card" style={{ marginTop: 18 }}>
            <div className="panel-head">
              <div>
                <h3>OOD Detector Justification &amp; Data-Quality Notes</h3>
                <p>{oodResults.detector_comparison_note}</p>
              </div>
              <span className="panel-badge warn">Experimental Checks (Not Clinical Intervals)</span>
            </div>
            <div className="ood-feature-summary">
              <div>
                <strong>Test Out-of-Range Feature Counts:</strong>{' '}
                {Object.keys(oodResults.test_plausibility.out_of_range_feature_counts).length
                  ? Object.entries(oodResults.test_plausibility.out_of_range_feature_counts)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(' · ')
                  : 'None'}
              </div>
              <div style={{ marginTop: 6 }}>
                <strong>Train Out-of-Range Feature Counts:</strong>{' '}
                {Object.keys(oodResults.train_plausibility.out_of_range_feature_counts).length
                  ? Object.entries(oodResults.train_plausibility.out_of_range_feature_counts)
                    .map(([k, v]) => `${k}: ${v}`)
                    .join(' · ')
                  : 'None'}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
