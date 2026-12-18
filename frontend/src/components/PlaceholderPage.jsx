import React, { useState } from 'react';
import {
  LayoutDashboard,
  FileSearch,
  Sparkles,
  LineChart,
  Settings,
  ArrowRight,
  Clock,
  FileUp
} from 'lucide-react';
import { uploadSampleReport } from '../api/datasetsApi';

const MODULE_META = {
  dashboard: {
    title: 'Research Dashboard',
    stage: 'Future Stage (System Summary)',
    icon: LayoutDashboard,
    description:
      'Unified project home aggregating dataset readiness, OCR pipeline status, model benchmarks, and safety evaluation metrics once subsequent stages are built.',
    planned: [
      'Cross-stage experiment readiness summary',
      'Recent lab report validation runs (pending MongoDB integration)',
      'Abstention and safety compliance overview'
    ]
  },
  'lab-report-analysis': {
    title: 'Lab Report Analysis',
    stage: 'Stage 3–4 (OCR & Structured Extraction)',
    icon: FileSearch,
    description:
      'PDF and image laboratory report ingestion, OCR text extraction, structured biomarker normalization, and range validation will be implemented in Stage 3.',
    planned: [
      'PDF text extraction and OCR for scanned lab reports',
      'Structured CBC biomarker parsing & unit normalization',
      'Out-of-range flagging and extraction confidence scoring'
    ],
    includeStage1UploadTest: true
  },
  'ai-interpretation': {
    title: 'AI Interpretation',
    stage: 'Stage 5–6 (RAG & Uncertainty-Aware Generation)',
    icon: Sparkles,
    description:
      'Evidence-grounded LLM interpretation with trusted medical source retrieval (RAG), claim verification, and uncertainty-based abstention will be implemented in Stages 5–6.',
    planned: [
      'Trusted medical reference retrieval (RAG)',
      'Uncertainty scoring and selective abstention policy',
      'Evidence-grounded claim verification without fabricated diagnoses'
    ]
  },
  'model-evaluation': {
    title: 'Model Evaluation',
    stage: 'Stage 7 (Safety & Benchmark Evaluation)',
    icon: LineChart,
    description:
      'Leakage-aware baseline ML evaluation, uncertainty calibration metrics, and hallucination/safety test suites will be implemented in Stage 7.',
    planned: [
      'Leakage-aware train/validation/test split benchmarks',
      'Calibration, precision-recall, and abstention trade-off curves',
      'Clinical claim-grounding and safety regression tests'
    ]
  },
  settings: {
    title: 'Settings',
    stage: 'Future Stage (Configuration & Persistence)',
    icon: Settings,
    description:
      'Runtime configuration, persistence preferences, and research experiment settings will be added when user accounts and MongoDB storage are integrated.',
    planned: [
      'Model and RAG endpoint configuration',
      'Uncertainty abstention threshold controls',
      'Persistence & audit-safe logging preferences'
    ]
  }
};

export default function PlaceholderPage({ moduleId, onNavigateDatasetAnalysis }) {
  const meta = MODULE_META[moduleId] || MODULE_META.dashboard;
  const Icon = meta.icon;

  const [file, setFile] = useState(null);
  const [uploadStatus, setUploadStatus] = useState('');
  const [uploading, setUploading] = useState(false);

  async function handleUploadTest(e) {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setUploadStatus('Uploading file to starter endpoint…');
    try {
      const result = await uploadSampleReport(file);
      setUploadStatus(result.message || 'File received by server.');
    } catch (err) {
      setUploadStatus(err.message || 'Upload failed.');
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="placeholder-wrap">
      <div className="placeholder-card">
        <div className="placeholder-badge">
          <Clock size={14} />
          <span>{meta.stage}</span>
        </div>

        <div className="placeholder-head">
          <div className="placeholder-icon">
            <Icon size={24} />
          </div>
          <div>
            <h1>{meta.title}</h1>
            <p>{meta.description}</p>
          </div>
        </div>

        <div className="placeholder-roadmap-box">
          <h3>Planned Capabilities</h3>
          <ul>
            {meta.planned.map(item => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="placeholder-actions">
          <button type="button" className="btn-primary" onClick={onNavigateDatasetAnalysis}>
            <span>Open Dataset Analysis (Stage 2)</span>
            <ArrowRight size={15} />
          </button>
        </div>
      </div>

      {meta.includeStage1UploadTest && (
        <div className="panel-card" style={{ marginTop: 18 }}>
          <div className="panel-head">
            <div className="upload-head-copy">
              <div className="upload-mini-icon">
                <FileUp size={18} />
              </div>
              <div>
                <h3>Stage 1 File Upload Endpoint Check</h3>
                <p>
                  Verifies raw PDF/PNG/JPEG file transfer to <code className="inline-code">POST /api/reports</code>. OCR and biomarker extraction are not implemented yet.
                </p>
              </div>
            </div>
            <span className="panel-badge blue">Stage 1 Endpoint</span>
          </div>

          <form className="upload-form" onSubmit={handleUploadTest}>
            <label className="file-select">
              <input
                type="file"
                accept="application/pdf,image/png,image/jpeg"
                onChange={e => setFile(e.target.files?.[0] || null)}
              />
              <span>{file ? file.name : 'Select sample PDF, PNG, or JPEG (max 10 MB)'}</span>
            </label>
            <button type="submit" className="btn-secondary" disabled={!file || uploading}>
              {uploading ? 'Uploading…' : 'Test Upload'}
            </button>
          </form>

          {uploadStatus && <div className="upload-status">{uploadStatus}</div>}
        </div>
      )}
    </div>
  );
}
