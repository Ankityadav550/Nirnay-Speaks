import React, { useEffect, useRef, useState } from 'react';
import {
  FileUp,
  UploadCloud,
  CheckCircle2,
  Clock,
  AlertTriangle,
  FileText,
  X,
  RotateCcw,
  ArrowRight,
  FolderClock
} from 'lucide-react';
import { extractReportById, uploadReportFile } from '../api/reportsApi';
import { formatFileSize } from '../utils/settingsStore';
import LabReportReviewPanel from './LabReportReviewPanel';
import LabInterpretationPanel from './LabInterpretationPanel';

const MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED_MIMES = ['application/pdf', 'image/png', 'image/jpeg'];
const ALLOWED_EXTS = ['.pdf', '.png', '.jpg', '.jpeg'];


function validateClientFile(candidate) {
  if (!candidate) return 'Please select a file.';
  const ext = candidate.name ? `.${candidate.name.split('.').pop().toLowerCase()}` : '';
  if (!ALLOWED_MIMES.includes(candidate.type) && !ALLOWED_EXTS.includes(ext)) {
    return 'Unsupported file type. Only PDF, PNG, and JPEG files are accepted.';
  }
  if (candidate.size <= 0) {
    return 'Selected file is empty.';
  }
  if (candidate.size > MAX_BYTES) {
    return 'File exceeds the 10 MB maximum upload limit.';
  }
  return '';
}

export default function AnalyzeReportPage({ onOpenReportDetails, onNavigateMyReports, persistenceStatus }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [activeReport, setActiveReport] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadError, setUploadError] = useState('');

  useEffect(() => {
    if (!file || !file.type.startsWith('image/')) {
      setPreviewUrl('');
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function handleSelectFile(candidate) {
    if (uploading || extracting || !candidate) return;
    const err = validateClientFile(candidate);
    setUploadResult(null);
    setActiveReport(null);
    if (err) {
      setFile(null);
      setUploadError(err);
      return;
    }
    setUploadError('');
    setFile(candidate);
  }

  function handleClearFile() {
    if (uploading || extracting) return;
    setFile(null);
    setUploadError('');
    setUploadResult(null);
    setActiveReport(null);
    if (inputRef.current) inputRef.current.value = '';
  }

  async function handleUpload(e) {
    e?.preventDefault?.();
    if (!file || uploading || extracting) return;
    setUploading(true);
    setUploadError('');
    setUploadResult(null);
    setActiveReport(null);
    try {
      const res = await uploadReportFile(file);
      setUploadResult(res);
      setActiveReport(res.report);
      setUploading(false);

      // Automatically trigger Stage 5 PDF/OCR extraction after safe upload
      setExtracting(true);
      try {
        const extRes = await extractReportById(res.report.reportId);
        setActiveReport(extRes.report);
      } catch (extErr) {
        setUploadError(extErr.message || 'File was uploaded, but OCR extraction failed. You can retry inside the review panel.');
      } finally {
        setExtracting(false);
      }
    } catch (err) {
      setUploadError(err.message || 'Upload failed. Check backend and database availability.');
      setUploading(false);
    }
  }

  const dbOffline = persistenceStatus && !persistenceStatus.connected;

  return (
    <div className="user-page-wrap">
      <div className="page-header">
        <div className="page-eyebrow">LABORATORY REPORT</div>
        <h1>Analyze Your Lab Report</h1>
        <p>
          Upload your laboratory report and we'll help you understand your results in simple language.
        </p>
      </div>

      {dbOffline && (
        <div className="error-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>Database Persistence Unavailable</strong>
              <p>{persistenceStatus.message}. Uploads cannot be saved until MongoDB is running.</p>
            </div>
          </div>
        </div>
      )}

      <section className="panel-card upload-hero-card">
        <div className="panel-head wrap-head">
          <div className="upload-head-copy">
            <div className="upload-mini-icon">
              <FileUp size={20} />
            </div>
            <div>
              <h2>Step 1 · Upload Laboratory Report</h2>
              <p>
                Supported formats: <strong>PDF, PNG, JPEG</strong> · Maximum file size: <strong>10 MB</strong> · Do not upload real patient reports.
              </p>
            </div>
          </div>
          <span className="status-chip ready"><CheckCircle2 size={13} /> Persistent Upload Active</span>
        </div>

        {/* Drag and Drop Zone */}
        <div
          className={`dropzone ${dragActive ? 'drag-active' : ''} ${uploading ? 'disabled' : ''}`}
          onDragOver={e => {
            e.preventDefault();
            if (!uploading) setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={e => {
            e.preventDefault();
            setDragActive(false);
            if (!uploading && e.dataTransfer?.files?.[0]) {
              handleSelectFile(e.dataTransfer.files[0]);
            }
          }}
        >
          <input
            ref={inputRef}
            id="report-file-input"
            type="file"
            className="sr-only"
            accept="application/pdf,image/png,image/jpeg,.pdf,.png,.jpg,.jpeg"
            disabled={uploading}
            onChange={e => handleSelectFile(e.target.files?.[0] || null)}
          />

          <UploadCloud size={28} className="dropzone-icon" />
          <div className="dropzone-copy">
            <strong>Drag and drop your lab report here</strong>
            <span>or browse from your computer (PDF, PNG, or JPEG up to 10 MB)</span>
          </div>
          <label htmlFor="report-file-input" className="btn-secondary">
            Choose File
          </label>
        </div>

        {/* Selected File Preview & Controls */}
        {file && (
          <div className="selected-file-card">
            <div className="selected-file-info">
              {previewUrl ? (
                <img src={previewUrl} alt="Selected lab report preview" className="file-thumb-preview" />
              ) : (
                <div className="pdf-thumb-badge">
                  <FileText size={22} />
                  <span>{file.type === 'application/pdf' ? 'PDF' : 'FILE'}</span>
                </div>
              )}
              <div>
                <div className="selected-file-name">{file.name}</div>
                <div className="selected-file-meta">
                  {file.type || 'Unknown type'} · {formatFileSize(file.size)}
                </div>
              </div>
            </div>

            <div className="selected-file-actions">
              <button type="button" className="btn-ghost" onClick={handleClearFile} disabled={uploading}>
                <X size={14} /> Remove
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={handleUpload}
                disabled={uploading || !file}
              >
                {uploading ? (
                  <>
                    <div className="spinner-inline" />
                    <span>Uploading &amp; Verifying…</span>
                  </>
                ) : (
                  <>
                    <FileUp size={15} />
                    <span>Upload Report</span>
                  </>
                )}
              </button>
            </div>
          </div>
        )}

        {uploadError && (
          <div className="error-banner" style={{ marginTop: 14, marginBottom: 0 }} role="alert">
            <div className="error-banner-left">
              <AlertTriangle size={17} />
              <div>
                <strong>Upload Failed</strong>
                <p>{uploadError}</p>
              </div>
            </div>
            {file && !uploading && (
              <button type="button" className="btn-secondary" onClick={handleUpload}>
                <RotateCcw size={14} /> Retry
              </button>
            )}
          </div>
        )}

        {uploadResult?.report && (
          <div className="upload-receipt-box" role="status">
            <div className="receipt-head">
              <CheckCircle2 size={18} />
              <strong>
                {extracting
                  ? 'Document Uploaded — Extracting Text & Laboratory Values…'
                  : activeReport?.processingStatus === 'confirmed'
                    ? 'Document Extracted & Confirmed by User'
                    : 'Document Uploaded & Extracted for Human Review'}
              </strong>
            </div>

            <div className="receipt-meta">
              <span><strong>Report ID:</strong> <code className="inline-code">{(activeReport || uploadResult.report).reportId}</code></span>
              <span><strong>Status:</strong> <code className="inline-code">{(activeReport || uploadResult.report).processingStatus}</code></span>
              <span><strong>File:</strong> {uploadResult.report.originalFilename} ({formatFileSize(uploadResult.report.fileSize)})</span>
            </div>

            <div className="receipt-status-checklist">
              <span><CheckCircle2 size={13} /> Document uploaded &amp; stored</span>
              <span>
                {extracting ? <Clock size={13} /> : <CheckCircle2 size={13} />}
                {extracting ? ' Running PDF/OCR extraction…' : ' Text & value extraction completed'}
              </span>
              <span>
                {activeReport?.confirmedByUser ? <CheckCircle2 size={13} /> : <Clock size={13} />}
                {activeReport?.confirmedByUser ? ' User review confirmed' : ' Review & confirm values below'}
              </span>
              <span>
                {activeReport?.latestInterpretationStatus
                  ? <CheckCircle2 size={13} />
                  : <Clock size={13} />}
                {activeReport?.latestInterpretationStatus
                  ? ` Interpretation status: ${activeReport.latestInterpretationStatus.replace(/_/g, ' ')}`
                  : ' Confirm values below to unlock Stage 7 interpretation'}
              </span>
            </div>

            <div className="receipt-actions">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onOpenReportDetails?.(uploadResult.report.reportId)}
              >
                <span>Open in Report History</span>
                <ArrowRight size={14} />
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigateMyReports?.()}
              >
                <FolderClock size={14} />
                <span>Go to My Reports</span>
              </button>
            </div>
          </div>
        )}
      </section>

      {activeReport && (
        <>
          {activeReport.confirmedByUser ? (
            <section className="panel-card" style={{ marginTop: 20 }}>
              <LabInterpretationPanel key={activeReport.reportId} report={activeReport} />
            </section>
          ) : (
            <section className="panel-card" style={{ marginTop: 20 }}>
              <LabReportReviewPanel
                report={activeReport}
                extracting={extracting}
                onReportUpdated={updated => setActiveReport(updated)}
              />
            </section>
          )}
        </>
      )}

    </div>
  );
}
