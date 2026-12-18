import React, { useCallback, useEffect, useState } from 'react';
import {
  FolderClock,
  FileUp,
  Search,
  Trash2,
  Eye,
  RefreshCw,
  AlertTriangle,
  FileText,
  X,
  Clock,
  CheckCircle2,
  ChevronLeft,
  ChevronRight
} from 'lucide-react';
import { deleteReportById, fetchReportById, fetchReports } from '../api/reportsApi';
import { formatAppDate, formatFileSize } from '../utils/settingsStore';
import LabReportReviewPanel from './LabReportReviewPanel';
import LabInterpretationPanel from './LabInterpretationPanel';

const STATUS_LABELS = {
  uploaded: 'Uploaded',
  processing: 'Processing',
  text_extracted: 'Text Extracted',
  values_extracted: 'Values Extracted',
  needs_review: 'Needs Review',
  confirmed: 'Confirmed',
  failed: 'Failed'
};

export default function MyReportsPage({
  onNavigate,
  initialReportId = '',
  onClearInitialReportId,
  dateFormat = 'locale_short',
  persistenceStatus
}) {
  const [reports, setReports] = useState([]);
  const [pagination, setPagination] = useState({ page: 1, limit: 10, total: 0, totalPages: 1 });
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [sort, setSort] = useState('newest');
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [persistenceError, setPersistenceError] = useState(false);

  const [selectedReport, setSelectedReport] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [confirmDeleteReport, setConfirmDeleteReport] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const loadList = useCallback(async () => {
    setLoading(true);
    setError('');
    setPersistenceError(false);
    try {
      const data = await fetchReports({ search, status: statusFilter, sort, page, limit: 10 });
      setReports(data.reports || []);
      setPagination(data.pagination || { page: 1, limit: 10, total: 0, totalPages: 1 });
    } catch (err) {
      if (err.code === 'PERSISTENCE_UNAVAILABLE' || err.status === 503) {
        setPersistenceError(true);
      }
      setError(err.message || 'Unable to load reports.');
      setReports([]);
    } finally {
      setLoading(false);
    }
  }, [search, statusFilter, sort, page]);

  useEffect(() => {
    loadList();
  }, [loadList]);

  useEffect(() => {
    if (!initialReportId) return;
    let active = true;
    setLoadingDetail(true);
    fetchReportById(initialReportId)
      .then(data => {
        if (active && data?.report) {
          setSelectedReport(data.report);
        }
      })
      .catch(() => {})
      .finally(() => {
        if (active) {
          setLoadingDetail(false);
          onClearInitialReportId?.();
        }
      });
    return () => {
      active = false;
    };
  }, [initialReportId, onClearInitialReportId]);

  async function handleOpenDetail(reportId) {
    setLoadingDetail(true);
    try {
      const data = await fetchReportById(reportId);
      setSelectedReport(data.report);
    } catch (err) {
      setError(err.message || 'Could not load report details.');
    } finally {
      setLoadingDetail(false);
    }
  }

  async function handleConfirmDelete() {
    if (!confirmDeleteReport) return;
    setDeleting(true);
    try {
      await deleteReportById(confirmDeleteReport.reportId);
      if (selectedReport?.reportId === confirmDeleteReport.reportId) {
        setSelectedReport(null);
      }
      setConfirmDeleteReport(null);
      await loadList();
    } catch (err) {
      setError(err.message || 'Could not delete report.');
    } finally {
      setDeleting(false);
    }
  }

  const dbOffline = persistenceError || (persistenceStatus && !persistenceStatus.connected);

  return (
    <div className="user-page-wrap">
      <div className="page-header ml-header-row">
        <div>
          <div className="page-eyebrow">REPORT HISTORY</div>
          <h1>My Reports</h1>
          <p>
            Manage uploaded laboratory report records stored in MongoDB. Extraction and interpretation modules will populate report details in upcoming stages.
          </p>
        </div>

        <div className="ml-actions">
          <button type="button" className="btn-secondary" onClick={loadList} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
          <button type="button" className="btn-primary" onClick={() => onNavigate('analyze-report')}>
            <FileUp size={15} />
            <span>Upload Report</span>
          </button>
        </div>
      </div>

      {dbOffline && (
        <div className="error-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>MongoDB Persistence Unavailable</strong>
              <p>
                {persistenceStatus?.message || error} Start MongoDB and verify <code className="inline-code">MONGODB_URI</code> in <code className="inline-code">server/.env</code>.
              </p>
            </div>
          </div>
        </div>
      )}

      {error && !dbOffline && (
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

      {/* Search, Filter & Sort Toolbar */}
      <div className="panel-card">
        <div className="eda-toolbar" style={{ marginBottom: 14 }}>
          <div className="search-box">
            <Search size={14} />
            <input
              type="search"
              placeholder="Search by filename…"
              value={search}
              onChange={e => {
                setSearch(e.target.value);
                setPage(1);
              }}
              aria-label="Search reports by filename"
            />
          </div>

          <div className="filter-controls-row">
            <select
              className="select-input"
              value={statusFilter}
              onChange={e => {
                setStatusFilter(e.target.value);
                setPage(1);
              }}
              aria-label="Filter by status"
            >
              <option value="all">All Statuses</option>
              {Object.entries(STATUS_LABELS).map(([k, lbl]) => (
                <option key={k} value={k}>{lbl}</option>
              ))}
            </select>

            <select
              className="select-input"
              value={sort}
              onChange={e => {
                setSort(e.target.value);
                setPage(1);
              }}
              aria-label="Sort reports"
            >
              <option value="newest">Newest First</option>
              <option value="oldest">Oldest First</option>
            </select>
          </div>
        </div>

        {loading ? (
          <div className="loading-panel" style={{ marginTop: 0 }}>
            <div className="spinner" />
            <span>Loading saved reports…</span>
          </div>
        ) : reports.length === 0 ? (
          <div className="empty-eval-card" style={{ marginTop: 0 }}>
            <FolderClock size={28} />
            <h2>No Reports Found</h2>
            <p>
              {search || statusFilter !== 'all'
                ? 'No saved reports match your current search or status filter.'
                : dbOffline
                  ? 'Connect MongoDB to store and list uploaded laboratory reports.'
                  : 'No laboratory reports have been uploaded yet. Upload a sample PDF or image to create your first persistent record.'}
            </p>
            {!dbOffline && (
              <button type="button" className="btn-primary" onClick={() => onNavigate('analyze-report')}>
                <FileUp size={15} />
                <span>Analyze a Lab Report</span>
              </button>
            )}
          </div>
        ) : (
          <>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Type</th>
                    <th className="num">Size</th>
                    <th>Status</th>
                    <th>Uploaded</th>
                    <th className="num">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {reports.map(rep => (
                    <tr key={rep.reportId}>
                      <td>
                        <div className="table-file-cell">
                          <FileText size={15} />
                          <span className="font-medium">{rep.originalFilename}</span>
                        </div>
                      </td>
                      <td className="mono">{rep.fileType?.toUpperCase()}</td>
                      <td className="num mono">{formatFileSize(rep.fileSize)}</td>
                      <td>
                        <span className={`report-status-pill ${rep.processingStatus}`}>
                          {STATUS_LABELS[rep.processingStatus] || rep.processingStatus}
                        </span>
                      </td>
                      <td>{formatAppDate(rep.uploadTimestamp, dateFormat)}</td>
                      <td className="num">
                        <div className="row-actions">
                          <button
                            type="button"
                            className="btn-ghost"
                            onClick={() => handleOpenDetail(rep.reportId)}
                          >
                            <Eye size={14} /> Details
                          </button>
                          <button
                            type="button"
                            className="btn-ghost danger-ghost"
                            onClick={() => setConfirmDeleteReport(rep)}
                          >
                            <Trash2 size={14} /> Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {pagination.totalPages > 1 && (
              <div className="pagination-bar">
                <span>
                  Page {pagination.page} of {pagination.totalPages} ({pagination.total} total)
                </span>
                <div className="row-actions">
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={page <= 1}
                    onClick={() => setPage(p => Math.max(1, p - 1))}
                  >
                    <ChevronLeft size={14} /> Prev
                  </button>
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={page >= pagination.totalPages}
                    onClick={() => setPage(p => Math.min(pagination.totalPages, p + 1))}
                  >
                    Next <ChevronRight size={14} />
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Report Detail Modal */}
      {(selectedReport || loadingDetail) && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Report Details">
          <div className="modal-card modal-xl">
            <div className="modal-head">
              <div>
                <div className="page-eyebrow">REPORT RECORD &amp; REVIEW</div>
                <h2>{selectedReport?.originalFilename || 'Loading report…'}</h2>
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setSelectedReport(null)}
                aria-label="Close report details"
              >
                <X size={16} />
              </button>
            </div>

            {loadingDetail ? (
              <div className="loading-panel">
                <div className="spinner" />
                <span>Loading report record…</span>
              </div>
            ) : selectedReport && (
              <div className="modal-body">
                <div className="detail-meta-grid">
                  <div><span>Report ID</span><strong className="mono">{selectedReport.reportId}</strong></div>
                  <div><span>Status</span><strong>{STATUS_LABELS[selectedReport.processingStatus] || selectedReport.processingStatus}</strong></div>
                  <div><span>File Type</span><strong className="mono">{selectedReport.fileType?.toUpperCase()} ({selectedReport.mimeType})</strong></div>
                  <div><span>File Size</span><strong className="mono">{formatFileSize(selectedReport.fileSize)}</strong></div>
                  <div><span>Uploaded</span><strong>{formatAppDate(selectedReport.uploadTimestamp, dateFormat)}</strong></div>
                  <div><span>Confirmed</span><strong>{selectedReport.confirmedByUser ? formatAppDate(selectedReport.confirmedAt, dateFormat) : 'Not yet confirmed'}</strong></div>
                </div>

                {selectedReport.errorInfo && (
                  <div className="error-banner" style={{ marginTop: 14 }}>
                    <div className="error-banner-left">
                      <AlertTriangle size={16} />
                      <div>
                        <strong>Extraction Error</strong>
                        <p>{selectedReport.errorInfo.message || JSON.stringify(selectedReport.errorInfo)}</p>
                      </div>
                    </div>
                  </div>
                )}

                {selectedReport.confirmedByUser ? (
                  <div style={{ marginTop: 16 }}>
                    <LabInterpretationPanel
                      key={selectedReport.reportId}
                      report={selectedReport}
                      dateFormat={dateFormat}
                      onInterpretationUpdated={() => loadList()}
                    />
                  </div>
                ) : (
                  <div style={{ marginTop: 16 }}>
                    <LabReportReviewPanel
                      report={selectedReport}
                      onReportUpdated={updated => {
                        setSelectedReport(updated);
                        loadList();
                      }}
                    />
                  </div>
                )}

                <div className="modal-footer">
                  <button
                    type="button"
                    className="btn-ghost danger-ghost"
                    onClick={() => setConfirmDeleteReport(selectedReport)}
                  >
                    <Trash2 size={14} /> Delete Report
                  </button>
                  <button type="button" className="btn-secondary" onClick={() => setSelectedReport(null)}>
                    Close
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {confirmDeleteReport && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Confirm Report Deletion">
          <div className="modal-card modal-sm">
            <div className="modal-head">
              <h3>Delete Report?</h3>
              <button type="button" className="btn-ghost" onClick={() => setConfirmDeleteReport(null)}>
                <X size={16} />
              </button>
            </div>
            <p className="modal-confirm-text">
              This will permanently remove <strong>{confirmDeleteReport.originalFilename}</strong> (<code className="inline-code">{confirmDeleteReport.reportId}</code>) from MongoDB and delete its stored file from disk.
            </p>
            <div className="modal-footer">
              <button type="button" className="btn-secondary" onClick={() => setConfirmDeleteReport(null)} disabled={deleting}>
                Cancel
              </button>
              <button type="button" className="btn-danger" onClick={handleConfirmDelete} disabled={deleting}>
                {deleting ? 'Deleting…' : 'Confirm Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
