import React, { useState } from 'react';
import {
  Database,
  LineChart,
  ShieldCheck,
  Sliders,
  FileText,
  ArrowLeft,
  FlaskConical,
  FileSearch
} from 'lucide-react';
import DatasetExplorerSection from './DatasetExplorerSection';
import ModelEvaluationPage from './ModelEvaluationPage';
import BenchmarkEvaluationSection from './BenchmarkEvaluationSection';
import ClaimAuditSection from './ClaimAuditSection';
import RobustnessValidationSection from './RobustnessValidationSection';
import ExperimentReportsSection from './ExperimentReportsSection';
import AuthGateCard from './AuthGateCard';
import { useAuth } from '../context/AuthContext';

export const RESEARCH_MODULES = [
  { id: 'datasets', label: 'Dataset Explorer', stage: 'Stage 2', icon: Database },
  { id: 'baselines', label: 'Baseline Experiments', stage: 'Stage 3', icon: LineChart },
  { id: 'reliability', label: 'Reliability & Leakage Audit', stage: 'Stage 3.5', icon: ShieldCheck },
  { id: 'uncertainty', label: 'Uncertainty & Selective Prediction', stage: 'Stage 4', icon: Sliders },
  { id: 'benchmark', label: 'LLM Benchmark Evaluation', stage: 'Stage 8A', icon: FlaskConical },
  { id: 'claim_audit', label: 'Claim Faithfulness & Audit', stage: 'Stage 8B', icon: FileSearch },
  { id: 'validation', label: 'Validation & Robustness', stage: 'Stage 8C-8D', icon: ShieldCheck },
  { id: 'reports', label: 'Experiment Reports', stage: 'Artifacts', icon: FileText }
];

export default function ResearchLabPage({ onBackToHome, onContextChange }) {
  const { isAuthenticated, isPrivileged, user } = useAuth();
  const [activeModule, setActiveModule] = useState('datasets');
  const [datasetSubTitle, setDatasetSubTitle] = useState('');

  function handleSelectModule(modId) {
    setActiveModule(modId);
    if (onContextChange) {
      const mod = RESEARCH_MODULES.find(m => m.id === modId);
      onContextChange(mod ? mod.label : '');
    }
  }

  return (
    <div className="research-lab-shell">
      <div className="research-lab-banner">
        <div className="research-banner-left">
          <div className="research-banner-icon">
            <FlaskConical size={20} />
          </div>
          <div>
            <div className="page-eyebrow">INTERNAL EVALUATION WORKSPACE</div>
            <h1>Research Lab</h1>
            <p>
              Dataset analysis, ML baselines, leakage audits, probability calibration, and selective abstention experiments. Separated from the end-user report workflow.
            </p>
          </div>
        </div>
        <button type="button" className="btn-secondary" onClick={onBackToHome}>
          <ArrowLeft size={14} />
          <span>Back to User Home</span>
        </button>
      </div>

      <nav className="research-module-tabs" aria-label="Research Lab Modules">
        {RESEARCH_MODULES.map(mod => {
          const Icon = mod.icon;
          const active = activeModule === mod.id;
          return (
            <button
              key={mod.id}
              type="button"
              className={`research-mod-tab ${active ? 'active' : ''}`}
              onClick={() => handleSelectModule(mod.id)}
            >
              <Icon size={15} />
              <span>{mod.label}</span>
              <span className="research-mod-stage">{mod.stage}</span>
            </button>
          );
        })}
      </nav>

      <div className="research-module-body">
        {activeModule !== 'datasets' && !isAuthenticated ? (
          <AuthGateCard
            title="Sign in to access Research Lab experiments"
            description="Dataset Explorer is public. Sign in to view evaluation artifacts; training, benchmark runs, and claim overrides require Researcher or Admin role."
          />
        ) : (
          <>
            {activeModule !== 'datasets' && !isPrivileged && (
              <div className="info-banner" role="status" style={{ marginBottom: 14 }}>
                Signed in as <strong>{user?.name}</strong> (<code>{user?.role}</code>) — read-only mode. Training models, running benchmarks, and submitting claim overrides require a <strong>Researcher</strong> or <strong>Admin</strong> account.
              </div>
            )}
            {activeModule === 'datasets' && (
          <DatasetExplorerSection
            onDatasetTitleChange={title => {
              setDatasetSubTitle(title);
              if (onContextChange) {
                onContextChange(title ? `Dataset Explorer · ${title}` : 'Dataset Explorer');
              }
            }}
          />
        )}

        {activeModule === 'baselines' && (
          <ModelEvaluationPage
            controlledSubView="baselines"
            onChangeSubView={sub => handleSelectModule(sub)}
            hideInnerTabs
          />
        )}

        {activeModule === 'reliability' && (
          <ModelEvaluationPage
            controlledSubView="reliability"
            onChangeSubView={sub => handleSelectModule(sub)}
            hideInnerTabs
          />
        )}

        {activeModule === 'uncertainty' && (
          <ModelEvaluationPage
            controlledSubView="uncertainty"
            onChangeSubView={sub => handleSelectModule(sub)}
            hideInnerTabs
          />
        )}

        {activeModule === 'benchmark' && (
          <BenchmarkEvaluationSection />
        )}

        {activeModule === 'claim_audit' && (
          <ClaimAuditSection />
        )}

        {activeModule === 'validation' && (
          <RobustnessValidationSection />
        )}

        {activeModule === 'reports' && (
          <ExperimentReportsSection onSelectLabModule={handleSelectModule} />
        )}
          </>
        )}
      </div>
    </div>
  );
}
