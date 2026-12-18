import React, { useEffect, useState } from 'react';
import { fetchReportById, fetchReports } from '../api/reportsApi';
import LabInterpretationPanel from './LabInterpretationPanel';
import LabReportReviewPanel from './LabReportReviewPanel';
import { FolderClock, AlertTriangle } from 'lucide-react';

export default function AskNirnayPage({ initialReportId = '', onClearInitialReportId }) {
  const [reports, setReports] = useState([]);
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchReports({ sort: 'newest', page: 1, limit: 50 })
      .then(async data => {
        if (!active) return;
        const list = data.reports || [];
        setReports(list);
        const preferredId = initialReportId || list.find(item => item.processingStatus === 'confirmed')?.reportId || list[0]?.reportId;
        if (preferredId) {
          const detail = await fetchReportById(preferredId);
          if (active) setSelected(detail.report);
        }
        onClearInitialReportId?.();
      })
      .catch(err => {
        if (active) setError(err.message || 'Could not load reports.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, [initialReportId, onClearInitialReportId]);

  async function switchReport(reportId) {
    setLoading(true);
    setError('');
    try {
      const detail = await fetchReportById(reportId);
      setSelected(detail.report);
    } catch (err) {
      setError(err.message || 'Could not open this report.');
    } finally {
      setLoading(false);
    }
  }

  if (loading) return <div className="loading-panel"><div className="spinner" /><span>Loading report…</span></div>;

  if (!selected) {
    return (
      <div className="user-page-wrap">
        <div className="page-header"><div className="page-eyebrow">ASK NIRNAY</div><h1>Your Report, Explained</h1></div>
        <div className="empty-eval-card"><FolderClock size={28} /><h3>No report is ready yet</h3>
          <p>Upload a report and confirm the extracted results before starting a conversation.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="user-page-wrap ask-nirnay-page">
      {reports.length > 1 && (
        <div className="report-switcher">
          <label htmlFor="report-context">Report</label>
          <select id="report-context" value={selected.reportId} onChange={e => switchReport(e.target.value)}>
            {reports.map(report => <option key={report.reportId} value={report.reportId}>{report.originalFilename}</option>)}
          </select>
        </div>
      )}
      {error && <div className="error-banner" role="alert"><AlertTriangle size={16} /> {error}</div>}
      {selected.confirmedByUser ? (
        <LabInterpretationPanel key={selected.reportId} report={selected} />
      ) : (
        <LabReportReviewPanel report={selected} onReportUpdated={setSelected} />
      )}
    </div>
  );
}
