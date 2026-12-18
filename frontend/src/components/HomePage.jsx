import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  FileText,
  FolderClock,
  MessageCircle,
  UploadCloud,
  AlertTriangle,
  CheckCircle2,
  Clock,
  ShieldAlert
} from 'lucide-react';
import { extractReportById, fetchReports, uploadReportFile } from '../api/reportsApi';
import { useAuth } from '../context/AuthContext';
import { formatAppDate } from '../utils/settingsStore';

const MAX_BYTES = 10 * 1024 * 1024;
const ACCEPTED = ['application/pdf', 'image/png', 'image/jpeg'];

export default function HomePage({ onNavigate, onOpenReportDetails, onOpenGlobalChat, persistenceStatus, dateFormat = 'locale_short' }) {
  const { isAuthenticated, openAuthModal } = useAuth();
  const inputRef = useRef(null);
  const [recentReports, setRecentReports] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState('');
  const [dragActive, setDragActive] = useState(false);

  function loadReports() {
    if (!isAuthenticated) {
      setRecentReports([]);
      setLoading(false);
      setError('');
      return;
    }
    setLoading(true);
    setError('');
    fetchReports({ sort: 'newest', page: 1, limit: 3 })
      .then(data => setRecentReports(data.reports || []))
      .catch(err => setError(err.message || 'Could not load recent reports.'))
      .finally(() => setLoading(false));
  }

  useEffect(() => {
    loadReports();
  }, [isAuthenticated]);

  function selectFile(file) {
    if (!file) return;
    const ext = file.name?.toLower?.().split('.').pop();
    if (!ACCEPTED.includes(file.type) && !['pdf', 'png', 'jpg', 'jpeg'].includes(ext)) {
      setUploadMessage('Please choose a PDF, PNG, or JPEG file.');
      setSelectedFile(null);
      return;
    }
    if (file.size <= 0) {
      setUploadMessage('The selected file is empty.');
      setSelectedFile(null);
      return;
    }
    if (file.size > MAX_BYTES) {
      setUploadMessage('Please choose a file smaller than 10 MB.');
      setSelectedFile(null);
      return;
    }
    setUploadMessage('');
    setSelectedFile(file);
  }

  async function uploadSelectedFile() {
    if (!selectedFile || uploading) return;
    if (!isAuthenticated) {
      openAuthModal('login', 'Please sign in to upload and analyze your lab report.');
      return;
    }
    setUploading(true);
    setUploadMessage('Uploading your report…');
    try {
      const uploaded = await uploadReportFile(selectedFile);
      setUploadMessage('Reading your report and preparing it for review…');
      const extracted = await extractReportById(uploaded.report.reportId);
      setSelectedFile(null);
      if (inputRef.current) inputRef.current.value = '';
      loadReports();
      if (extracted.report.processingStatus === 'confirmed') {
        onOpenReportDetails(extracted.report.reportId);
      } else {
        onNavigate('my-reports');
      }
    } catch (err) {
      setUploadMessage(err.message || 'Your report could not be uploaded. Please try again.');
    } finally {
      setUploading(false);
    }
  }

  function statusMeta(status) {
    if (status === 'confirmed') return { label: 'Ready to view', icon: CheckCircle2, tone: 'success' };
    if (status === 'needs_review' || status === 'values_extracted' || status === 'text_extracted') {
      return { label: 'Needs review', icon: AlertTriangle, tone: 'warning' };
    }
    if (status === 'processing') return { label: 'Processing', icon: Clock, tone: 'processing' };
    if (status === 'failed') return { label: 'Unable to process', icon: AlertTriangle, tone: 'warning' };
    return { label: 'Processing', icon: Clock, tone: 'processing' };
  }

  return (
    <div className="user-page-wrap premium-home">
      <section className="premium-hero">
        <div className="premium-hero-copy">
          <span className="premium-eyebrow"><ShieldAlert size={14} /> Personal report companion</span>
          <h1>Your lab report,<br /><span>made easier to understand.</span></h1>
          <p>Understand your results, explore what they mean, and get answers to your questions in simple language.</p>
          <div className="premium-hero-actions">
            <button type="button" className="premium-primary-btn" onClick={() => onNavigate('analyze-report')}>
              Analyze a Report <ArrowRight size={17} />
            </button>
            <button type="button" className="premium-secondary-btn" onClick={() => onNavigate('my-reports')}>
              <FolderClock size={16} /> Explore My Reports
            </button>
          </div>
        </div>

        <div className="premium-hero-visual" aria-label="Illustrative report preview">
          <div className="example-label">Example report view</div>
          <div className="premium-report-card">
            <div className="premium-report-card-head">
              <div className="premium-file-icon"><FileText size={20} /></div>
              <div><strong>Lab report</strong><span>Overview</span></div>
              <span className="premium-ready-dot">Ready</span>
            </div>
            <div className="premium-result-preview">
              <div><span>Example result</span><strong>Within range</strong></div>
              <div><span>Example result</span><strong className="attention-preview">Review</strong></div>
              <div><span>Example result</span><strong>Within range</strong></div>
            </div>
          </div>
          <div className="premium-ai-bubble">
            <div className="premium-ai-avatar"><MessageCircle size={16} /></div>
            <p>Your report is ready to explore. Let me explain it simply.</p>
          </div>
        </div>
      </section>

      <section className="premium-upload-card">
        <div className="premium-upload-copy">
          <div className="premium-upload-icon"><UploadCloud size={22} /></div>
          <div>
            <h2>Start with your report</h2>
            <p>Upload a laboratory report and get a simple explanation of the results.</p>
          </div>
        </div>
        <div
          className={`premium-dropzone ${dragActive ? 'drag-active' : ''}`}
          onDragOver={event => { event.preventDefault(); setDragActive(true); }}
          onDragLeave={() => setDragActive(false)}
          onDrop={event => {
            event.preventDefault();
            setDragActive(false);
            selectFile(event.dataTransfer?.files?.[0]);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg"
            onChange={event => selectFile(event.target.files?.[0])}
          />
          <div className="premium-dropzone-main">
            <UploadCloud size={21} />
            <span>{selectedFile ? selectedFile.name : 'Drop a PDF or image here'}</span>
          </div>
          <button type="button" className="premium-select-btn" onClick={() => inputRef.current?.click()} disabled={uploading}>
            {selectedFile ? 'Choose another file' : 'Select file'}
          </button>
        </div>
        <div className="premium-upload-footer">
          <span>PDF, PNG, JPG or JPEG · Maximum 10 MB</span>
          <button type="button" className="premium-primary-btn compact" onClick={uploadSelectedFile} disabled={!selectedFile || uploading}>
            {uploading ? 'Preparing…' : 'Upload My Report'} <ArrowRight size={15} />
          </button>
        </div>
        {uploadMessage && (
          <div className={uploadMessage.includes('could not') || uploadMessage.includes('Please') || uploadMessage.includes('smaller') || uploadMessage.includes('empty') ? 'premium-upload-error' : 'premium-upload-status'} role="status">
            {uploadMessage}
          </div>
        )}
      </section>

      <section className="premium-recent-section">
        <div className="premium-section-header">
          <div><h2>Your Recent Reports</h2><p>Continue where you left off.</p></div>
          {recentReports.length > 0 && (
            <button type="button" className="premium-text-link" onClick={() => onNavigate('my-reports')}>
              View All Reports <ArrowRight size={14} />
            </button>
          )}
        </div>
        {loading ? (
          <div className="loading-panel"><div className="spinner" /><span>Loading reports…</span></div>
        ) : error ? (
          <p className="muted">{error}</p>
        ) : recentReports.length === 0 ? (
          <div className="premium-empty-reports">
            <div className="premium-empty-icon"><FileText size={24} /></div>
            <div><strong>Your first report can start here</strong><p>Upload a report above to review it and ask questions.</p></div>
          </div>
        ) : (
          <div className="premium-report-grid">
            {recentReports.map(report => {
              const meta = statusMeta(report.processingStatus);
              const StatusIcon = meta.icon;
              return (
                <article className="premium-report-row" key={report.reportId}>
                  <div className="premium-report-row-icon"><FileText size={19} /></div>
                  <div className="premium-report-row-copy">
                    <strong>{report.originalFilename}</strong>
                    <span>{formatAppDate(report.uploadTimestamp, dateFormat)}</span>
                  </div>
                  <span className={`premium-status ${meta.tone}`}><StatusIcon size={12} /> {meta.label}</span>
                  <button type="button" className="premium-open-btn" onClick={() => onOpenReportDetails(report.reportId)}>
                    Open <ArrowRight size={14} />
                  </button>
                </article>
              );
            })}
          </div>
        )}
      </section>

      <section className="premium-ask-card">
        <div className="premium-ask-copy">
          <span className="premium-eyebrow"><MessageCircle size={14} /> Ask Nirnay</span>
          <h2>Have a question?</h2>
          <p>Ask about your results, understand unfamiliar terms, or learn what you may want to discuss with your doctor.</p>
          <button type="button" className="premium-primary-btn" onClick={onOpenGlobalChat}>
            Start a Conversation <ArrowRight size={16} />
          </button>
        </div>
        <div className="premium-chat-preview" aria-hidden="true">
          <div className="premium-chat-line muted-line">What does this result mean?</div>
          <div className="premium-chat-line answer-line">It compares your result with the range shown on your report.</div>
        </div>
      </section>
    </div>
  );
}
