import React, { useCallback, useEffect, useState } from 'react';
import { FileText, RefreshCw, AlertTriangle, CheckCircle2, Clock, FolderOpen } from 'lucide-react';
import {
  fetchMlStatus,
  fetchMlResults,
  fetchMlReliabilityAudit,
  fetchUncertaintyResults
} from '../api/mlApi';

export default function ExperimentReportsSection({ onSelectLabModule }) {
  const [loading, setLoading] = useState(true);
  const [mlStatus, setMlStatus] = useState(null);
  const [stage3, setStage3] = useState(null);
  const [stage35, setStage35] = useState(null);
  const [stage4, setStage4] = useState(null);
  const [error, setError] = useState('');

  const loadReports = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const st = await fetchMlStatus();
      setMlStatus(st);
      if (!st.available) {
        setStage3(null);
        setStage35(null);
        setStage4(null);
        return;
      }

      const [r3, r35, r4] = await Promise.allSettled([
        fetchMlResults(),
        fetchMlReliabilityAudit(),
        fetchUncertaintyResults()
      ]);

      setStage3(r3.status === 'fulfilled' ? r3.value : null);
      setStage35(r35.status === 'fulfilled' ? r35.value : null);
      setStage4(r4.status === 'fulfilled' ? r4.value : null);
    } catch (err) {
      setError(err.message || 'Could not load experiment reports.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  const reportCards = [
    {
      id: 'stage3',
      labTab: 'baselines',
      stage: 'Stage 3 · Baseline Experiments',
      title: 'CBC Baseline Classification Report',
      reportFile: 'backend/results/baseline_experiment_report.md',
      artifacts: [
        'dataset_audit.json',
        'experiment_summary.json',
        'model_metrics.json',
        'confusion_matrices.json',
        'classification_reports.json',
        'cross_validation.json',
        '5 × .joblib pipelines in backend/artifacts/'
      ],
      available: Boolean(stage3?.summary),
      timestamp: stage3?.summary?.trained_at,
      highlights: stage3?.summary
        ? [
            `Dataset: ${stage3.summary.dataset_name} (${stage3.summary.deduplicated_rows} deduplicated rows, ${stage3.summary.split_info?.train_rows}/${stage3.summary.split_info?.test_rows} split)`,
            `Models trained: ${stage3.summary.models_trained?.length}`,
            `Top held-out Macro F1: ${stage3.summary.comparison_table?.[0]?.display_name} (${stage3.summary.comparison_table?.[0]?.macro_f1})`
          ]
        : []
    },
    {
      id: 'stage35',
      labTab: 'reliability',
      stage: 'Stage 3.5 · Reliability & Leakage Audit',
      title: 'Model Performance Validation & Data Leakage Audit',
      reportFile: 'backend/results/reliability_audit/reliability_audit_report.md',
      artifacts: [
        'leakage_audit.json',
        'duplicate_audit.json',
        'repeated_holdout_results.json',
        'feature_ablation_results.json',
        'decision_tree_complexity_results.json',
        'class_imbalance_analysis.json'
      ],
      available: Boolean(stage35?.leakage_audit),
      timestamp: null,
      highlights: stage35?.leakage_audit
        ? [
            `Code/split leakage confirmed: ${stage35.leakage_audit.scientific_verdict?.confirmed_code_or_split_leakage ? 'Yes' : 'None'}`,
            `Un-deduplicated split hazard: ${stage35.duplicate_audit?.original_dataset?.if_split_without_dedup_exact_test_in_train_count} exact test rows leaked`,
            `Anomalous clinical bounds features: ${stage35.leakage_audit.anomalous_clinical_values?.length} features flagged`
          ]
        : []
    },
    {
      id: 'stage4',
      labTab: 'uncertainty',
      stage: 'Stage 4 · Uncertainty & Selective Prediction',
      title: 'Calibration, OOD Detection & Risk–Coverage Report',
      reportFile: 'backend/results/stage4_uncertainty/stage4_report.md',
      artifacts: [
        'uncertainty_metrics.json',
        'calibration_results.json',
        'calibration_curves.json',
        'reliability_diagrams_data.json',
        'selective_prediction_results.json',
        'risk_coverage_results.json',
        'threshold_selection_results.json',
        'ood_results.json',
        'per_class_uncertainty.json',
        'stage4_summary.json',
        'stage4_runtime_bundle.joblib'
      ],
      available: Boolean(stage4?.stage4_summary),
      timestamp: stage4?.stage4_summary?.generated_at,
      highlights: stage4?.stage4_summary
        ? [
            `Models evaluated: ${stage4.stage4_summary.evaluated_models?.length}`,
            `Reference model: ${stage4.stage4_summary.primary_reference_model}`,
            `Training-OOF thresholds: min_conf=${stage4.stage4_summary.recommended_thresholds?.min_confidence}, max_ood=${stage4.stage4_summary.recommended_thresholds?.max_ood_distance}`
          ]
        : []
    }
  ];

  return (
    <div>
      <div className="page-header ml-header-row">
        <div>
          <div className="page-eyebrow">GENERATED ARTIFACTS &amp; DOCUMENTATION</div>
          <h2>Experiment Reports</h2>
          <p>
            Summary inventory of machine-readable JSON results, trained `.joblib` pipelines, and Markdown technical reports saved by the Python ML service.
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={loadReports} disabled={loading}>
          <RefreshCw size={14} className={loading ? 'spin' : ''} />
          <span>Refresh Reports</span>
        </button>
      </div>

      {mlStatus && !mlStatus.available && (
        <div className="error-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>Python ML Service Unavailable</strong>
              <p>
                {mlStatus.message} Start FastAPI on port 8000 to inspect live generated reports and artifact summaries.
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
              <strong>Error Loading Reports</strong>
              <p>{error}</p>
            </div>
          </div>
        </div>
      )}

      {loading ? (
        <div className="loading-panel" aria-busy="true">
          <div className="spinner" />
          <span>Inspecting saved experiment reports and artifacts…</span>
        </div>
      ) : (
        <div className="reports-grid">
          {reportCards.map(card => (
            <div className="panel-card report-card" key={card.id}>
              <div className="panel-head">
                <div>
                  <span className="report-stage-label">{card.stage}</span>
                  <h3>{card.title}</h3>
                </div>
                <span className={`status-chip ${card.available ? 'ready' : 'upcoming'}`}>
                  {card.available ? <CheckCircle2 size={12} /> : <Clock size={12} />}
                  {card.available ? 'Generated' : 'Not Generated'}
                </span>
              </div>

              <div className="report-path-row">
                <FileText size={14} />
                <code className="inline-code">{card.reportFile}</code>
              </div>

              {card.timestamp && (
                <div className="report-time">Generated UTC: <span className="mono">{card.timestamp}</span></div>
              )}

              {card.available ? (
                <ul className="report-highlights">
                  {card.highlights.map(h => <li key={h}>{h}</li>)}
                </ul>
              ) : (
                <p className="report-missing-msg">
                  Results have not been generated yet for this stage. Open the module tab to execute the pipeline.
                </p>
              )}

              <div className="report-artifacts-box">
                <div className="artifacts-title"><FolderOpen size={13} /> Saved Artifacts</div>
                <div className="artifacts-chips">
                  {card.artifacts.map(art => <span key={art} className="mono">{art}</span>)}
                </div>
              </div>

              <div className="report-card-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => onSelectLabModule(card.labTab)}
                >
                  Open Module
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
