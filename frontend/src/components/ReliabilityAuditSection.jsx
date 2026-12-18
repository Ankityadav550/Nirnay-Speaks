import React from 'react';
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
  ShieldCheck,
  AlertTriangle,
  Play,
  RefreshCw,
  GitBranch,
  Copy,
  Layers
} from 'lucide-react';

function fmt(val, decimals = 4) {
  if (val === null || val === undefined) return 'N/A';
  return Number(val).toFixed(decimals);
}

function AuditTooltip({ active, payload, label }) {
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

export default function ReliabilityAuditSection({
  auditBundle,
  loading,
  running,
  error,
  onRunAudit,
  onRefreshAudit
}) {
  if (loading) {
    return (
      <div className="loading-panel" aria-busy="true">
        <div className="spinner" />
        <span>Loading Stage 3.5 reliability and data leakage audit results…</span>
      </div>
    );
  }

  if (!auditBundle) {
    return (
      <div className="empty-eval-card">
        <ShieldCheck size={28} />
        <h2>Stage 3.5 Reliability &amp; Leakage Audit Not Run Yet</h2>
        <p>
          Run the independent Stage 3.5 audit to test repeated 10-split holdout variance, feature ablation, Decision Tree depth complexity, near-duplicate overlap, and training-only class weighting without modifying Stage 3 baseline results.
        </p>
        {error && <p className="text-amber">{error}</p>}
        <button type="button" className="btn-primary" onClick={onRunAudit} disabled={running}>
          <Play size={14} />
          <span>{running ? 'Running Audit Experiments…' : 'Run Reliability Audit'}</span>
        </button>
      </div>
    );
  }

  const leakage = auditBundle.leakage_audit;
  const duplicates = auditBundle.duplicate_audit;
  const holdout = auditBundle.repeated_holdout_results;
  const ablation = auditBundle.feature_ablation_results;
  const dtStudy = auditBundle.decision_tree_complexity_results;
  const imbalance = auditBundle.class_imbalance_analysis;

  const repeatedChartData = (holdout?.repeated_holdout_summary || []).map(row => ({
    name: row.display_name.replace(' Classifier', ''),
    fullLabel: row.display_name,
    'Mean Macro F1': row.macro_f1_mean,
    'Min Macro F1': row.macro_f1_min,
    'Mean Bal. Acc': row.balanced_accuracy_mean
  }));

  const ablationChartData = (ablation?.experiments || []).map(exp => ({
    name: exp.ablation_id === 'all_features'
      ? 'All 14'
      : exp.ablation_id.replace('minus_top_', '-Top '),
    fullLabel: exp.label,
    'Decision Tree': exp.models.decision_tree.macro_f1,
    'Random Forest': exp.models.random_forest.macro_f1,
    HistGB: exp.models.hist_gradient_boosting.macro_f1,
    'Log. Reg': exp.models.logistic_regression.macro_f1
  }));

  const dtChartData = (dtStudy?.regimes || []).map(reg => ({
    name: reg.regime_id.replace('max_depth_', 'Depth ').replace('unrestricted', 'Unrestricted').replace('pruned_ccp', 'Pruned'),
    fullLabel: reg.label,
    'Train Acc': reg.train_accuracy,
    'Test Acc': reg.test_accuracy,
    'Test Macro F1': reg.macro_f1,
    '5-Fold CV F1': reg.cv_mean_macro_f1
  }));

  const singleFeatureData = (leakage?.feature_predictability || []).slice(0, 10).map(row => ({
    name: row.feature,
    fullLabel: row.feature,
    'Single-Feature CV F1': row.single_feature_cv_macro_f1,
    'RF Importance': row.rf_importance
  }));

  const dtRepeated = (holdout?.repeated_holdout_summary || []).find(r => r.model_key === 'decision_tree');

  return (
    <div className="reliability-audit-wrap">
      <div className="audit-toolbar">
        <div className="audit-badge-row">
          <span className="panel-badge teal">Independent Stage 3.5 Audit</span>
          <span className="panel-badge blue">Original Stage 3 Baselines Preserved</span>
        </div>
        <div className="ml-actions">
          <button type="button" className="btn-secondary" onClick={onRefreshAudit} disabled={running}>
            <RefreshCw size={14} />
            <span>Refresh Audit</span>
          </button>
          <button type="button" className="btn-primary" onClick={onRunAudit} disabled={running}>
            <Play size={14} />
            <span>{running ? 'Running Audit…' : 'Re-Run Reliability Audit'}</span>
          </button>
        </div>
      </div>

      {/* Scientific Verdict Strip */}
      <div className="audit-verdict-grid">
        <div className="audit-verdict-card ok">
          <div className="verdict-top">
            <ShieldCheck size={17} />
            <span>Code / Split Leakage</span>
          </div>
          <strong>None Confirmed</strong>
          <p>
            Target excluded from features; imputers/scalers fit inside <code className="inline-code">Pipeline</code> on training data; 49 exact duplicates removed prior to splitting.
          </p>
        </div>

        <div className="audit-verdict-card warn">
          <div className="verdict-top">
            <AlertTriangle size={17} />
            <span>Why 100% Occurred</span>
          </div>
          <strong>
            {dtRepeated ? `${dtRepeated.perfect_100_count}/10 Splits` : 'Split-Sensitive'} · Depth 5
          </strong>
          <p>
            Decision Tree hits 100% only on {dtRepeated?.perfect_100_count ?? 2} of 10 stratified splits (10-split Macro F1: {fmt(dtRepeated?.macro_f1_mean)} ± {fmt(dtRepeated?.macro_f1_std)}). A compact depth-5 cut structure on MCV/HGB/MCHC/PLT/WBC separates this dataset.
          </p>
        </div>

        <div className="audit-verdict-card warn">
          <div className="verdict-top">
            <Copy size={17} />
            <span>Un-Deduplicated Split Hazard</span>
          </div>
          <strong>
            {duplicates?.original_dataset?.if_split_without_dedup_exact_test_in_train_count} Test Rows ({duplicates?.original_dataset?.if_split_without_dedup_contamination_pct}%)
          </strong>
          <p>
            Without deduplication, {duplicates?.original_dataset?.if_split_without_dedup_exact_test_in_train_count} held-out test rows appear verbatim in training. Deduplication reduces overlap to 0.
          </p>
        </div>

        <div className="audit-verdict-card info">
          <div className="verdict-top">
            <Layers size={17} />
            <span>Provenance &amp; Data Anomalies</span>
          </div>
          <strong>{leakage?.anomalous_clinical_values?.length || 0} Features Out-of-Range</strong>
          <p>
            Local provenance is undocumented; CSV includes physiological anomalies (e.g., negative HGB/MCV, HCT &gt; 100%). Results are dataset-specific, not clinically validated.
          </p>
        </div>
      </div>

      {/* Repeated Holdout & Single Feature Charts */}
      <div className="charts-grid-2" style={{ marginTop: 18 }}>
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>10-Split Repeated Stratified Holdout Validation</h3>
              <p>Mean vs. worst-split Macro F1 and Balanced Accuracy across 10 reproducible seeds</p>
            </div>
          </div>
          <div className="chart-box" style={{ height: 260 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={repeatedChartData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip content={<AuditTooltip />} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Mean Macro F1" fill="#0d9488" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Min Macro F1" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Mean Bal. Acc" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Single-Feature Leakage Check vs. RF Importance</h3>
              <p>Max single-feature CV Macro F1 is {leakage?.single_feature_summary?.max_single_feature_cv_macro_f1} ({leakage?.single_feature_summary?.top_single_feature}) — no single feature solves the task</p>
            </div>
          </div>
          <div className="chart-box" style={{ height: 260 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={singleFeatureData} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis domain={[0, 0.6]} tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip content={<AuditTooltip />} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Single-Feature CV F1" fill="#2563eb" radius={[4, 4, 0, 0]} />
                <Bar dataKey="RF Importance" fill="#0d9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Feature Ablation & Decision Tree Complexity */}
      <div className="charts-grid-2" style={{ marginTop: 18 }}>
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Controlled Feature Ablation (Macro F1)</h3>
              <p>Sequential removal of training-ranked top features ({ablation?.top_ranked_features?.slice(0, 3).join(', ')})</p>
            </div>
          </div>
          <div className="chart-box" style={{ height: 255 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={ablationChartData} margin={{ top: 10, right: 16, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip content={<AuditTooltip />} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="Decision Tree" stroke="#0d9488" strokeWidth={2.5} />
                <Line type="monotone" dataKey="Random Forest" stroke="#2563eb" strokeWidth={2.5} />
                <Line type="monotone" dataKey="HistGB" stroke="#6366f1" strokeWidth={2} />
                <Line type="monotone" dataKey="Log. Reg" stroke="#f59e0b" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Decision Tree Complexity &amp; Pruning Study</h3>
              <p>Depth 3 vs. Depth 5 vs. Depth 10 vs. Unrestricted vs. Cost-Complexity Pruned</p>
            </div>
            <span className="panel-badge blue">
              <GitBranch size={12} /> α={dtStudy?.ccp_alpha_selected_via_train_cv}
            </span>
          </div>
          <div className="chart-box" style={{ height: 255 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dtChartData} margin={{ top: 10, right: 16, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis domain={[0.75, 1.02]} tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip content={<AuditTooltip />} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Test Acc" fill="#2563eb" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Test Macro F1" fill="#0d9488" radius={[4, 4, 0, 0]} />
                <Bar dataKey="5-Fold CV F1" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Detailed Audit Tables */}
      <div className="charts-grid-2" style={{ marginTop: 18 }}>
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Decision Tree Structure Across Depth Regimes</h3>
              <p>{dtStudy?.complexity_finding}</p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th>Regime</th>
                  <th className="num">Depth</th>
                  <th className="num">Leaves</th>
                  <th className="num">Train Acc</th>
                  <th className="num">Test Acc</th>
                  <th className="num">Macro F1</th>
                  <th className="num">CV F1</th>
                </tr>
              </thead>
              <tbody>
                {(dtStudy?.regimes || []).map(reg => (
                  <tr key={reg.regime_id}>
                    <td className="font-medium">{reg.label}</td>
                    <td className="num mono">{reg.tree_depth}</td>
                    <td className="num mono">{reg.leaf_count}</td>
                    <td className="num mono">{fmt(reg.train_accuracy)}</td>
                    <td className="num mono">{fmt(reg.test_accuracy)}</td>
                    <td className="num mono">{fmt(reg.macro_f1)}</td>
                    <td className="num mono">{fmt(reg.cv_mean_macro_f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Class Imbalance: Training-Only Balanced Weighting</h3>
              <p>{imbalance?.note}</p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">Unweighted F1</th>
                  <th className="num">Balanced F1</th>
                  <th className="num">Δ F1</th>
                  <th className="num">Balanced Acc (Unw → Bal)</th>
                </tr>
              </thead>
              <tbody>
                {(imbalance?.model_comparisons || []).map(row => (
                  <tr key={row.model_key}>
                    <td className="font-medium">{row.display_name}</td>
                    <td className="num mono">{fmt(row.unweighted.macro_f1)}</td>
                    <td className="num mono">{fmt(row.balanced_class_weight.macro_f1)}</td>
                    <td className="num mono" style={{ color: row.macro_f1_delta >= 0 ? '#059669' : '#dc2626' }}>
                      {row.macro_f1_delta >= 0 ? `+${fmt(row.macro_f1_delta)}` : fmt(row.macro_f1_delta)}
                    </td>
                    <td className="num mono">
                      {fmt(row.unweighted.balanced_accuracy)} → {fmt(row.balanced_class_weight.balanced_accuracy)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Anomalous Values Table */}
      <div className="panel-card" style={{ marginTop: 18 }}>
        <div className="panel-head">
          <div>
            <h3>Detected Out-of-Range Physiological Values in Source CSV</h3>
            <p>
              Empirical data-quality anomalies observed in <code className="inline-code">diagnosed_cbc_data_v4.csv</code> (retained unmodified for baseline comparability).
            </p>
          </div>
          <span className="panel-badge warn">Data Quality Finding</span>
        </div>
        <div className="table-scroll">
          <table className="data-table compact">
            <thead>
              <tr>
                <th>Feature</th>
                <th className="num">Observed Min</th>
                <th className="num">Observed Max</th>
                <th className="num">Plausible Bounds</th>
                <th className="num">Below Bound</th>
                <th className="num">Above Bound</th>
              </tr>
            </thead>
            <tbody>
              {(leakage?.anomalous_clinical_values || []).map(row => (
                <tr key={row.feature}>
                  <td className="font-medium mono">{row.feature}</td>
                  <td className="num mono">{row.min}</td>
                  <td className="num mono">{row.max}</td>
                  <td className="num mono">[{row.expected_bounds[0]}, {row.expected_bounds[1]}]</td>
                  <td className="num mono">{row.below_bound_count}</td>
                  <td className="num mono">{row.above_bound_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
