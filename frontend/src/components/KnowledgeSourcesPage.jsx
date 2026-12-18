import React, { useCallback, useEffect, useState } from 'react';
import {
  BookOpenCheck,
  Plus,
  Search,
  ExternalLink,
  Pencil,
  Trash2,
  X,
  RefreshCw,
  AlertTriangle,
  ShieldCheck,
  UploadCloud,
  Database,
  Layers,
  Sparkles,
  FileText,
  BarChart3,
  RotateCw
} from 'lucide-react';
import {
  createSourceRecord,
  deleteSourceRecord,
  fetchKnowledgeIndexStatus,
  fetchRetrievalEvaluation,
  fetchSourceChunks,
  fetchSources,
  rebuildKnowledgeIndex,
  reprocessSourceRecord,
  retrieveKnowledgeEvidence,
  runRetrievalEvaluation,
  seedCuratedSources,
  updateSourceRecord,
  uploadKnowledgeDocument
} from '../api/sourcesApi';
import { formatAppDate } from '../utils/settingsStore';

const PUB_TYPE_LABELS = {
  guideline: 'Clinical Guideline',
  journal_article: 'Journal Article',
  reference_manual: 'Reference Manual',
  clinical_database: 'Clinical Database',
  textbook: 'Textbook',
  other: 'Other'
};

const INGESTION_STATUS_META = {
  indexed: { label: 'Indexed in FAISS', cls: 'backend-ready' },
  processing: { label: 'Processing', cls: 'upcoming' },
  queued: { label: 'Queued', cls: 'upcoming' },
  failed: { label: 'Ingestion Failed', cls: 'danger-chip' },
  not_ingested: { label: 'Metadata Only', cls: 'neutral-chip' }
};

const SAMPLE_QUERIES = [
  'What does low hemoglobin indicate such as anemia or iron deficiency?',
  'immune system leukocytes elevated during bacterial infection or inflammation',
  'tiny blood cell fragments that stick together and form clots to stop bleeding',
  'average size of red blood cells smaller than normal microcytic thalassemia'
];

const EMPTY_FORM = {
  title: '',
  organizationOrAuthor: '',
  url: '',
  publicationType: 'guideline',
  topics: '',
  publicationDate: '',
  licenseInfo: '',
  version: '1.0',
  description: '',
  notes: ''
};

function isValidWebUrl(raw) {
  try {
    const parsed = new URL(String(raw || '').trim());
    return ['http:', 'https:'].includes(parsed.protocol) && Boolean(parsed.hostname);
  } catch {
    return false;
  }
}

export default function KnowledgeSourcesPage({ dateFormat = 'locale_short', persistenceStatus, canManageSources = false }) {
  const [activeTab, setActiveTab] = useState('library'); // 'library' | 'retrieve'
  const [sources, setSources] = useState([]);
  const [availableTopics, setAvailableTopics] = useState([]);
  const [search, setSearch] = useState('');
  const [typeFilter, setTypeFilter] = useState('all');
  const [topicFilter, setTopicFilter] = useState('all');
  const [ingestionFilter, setIngestionFilter] = useState('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [persistenceError, setPersistenceError] = useState(false);

  const [indexStatus, setIndexStatus] = useState(null);
  const [seeding, setSeeding] = useState(false);
  const [rebuilding, setRebuilding] = useState(false);
  const [reprocessingId, setReprocessingId] = useState(null);
  const [actionBanner, setActionBanner] = useState('');

  // Add / Edit Reference Modal
  const [modalOpen, setModalOpen] = useState(false);
  const [editingId, setEditingId] = useState(null);
  const [form, setForm] = useState(EMPTY_FORM);
  const [formError, setFormError] = useState('');
  const [saving, setSaving] = useState(false);

  // Upload Knowledge Document Modal
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadForm, setUploadForm] = useState({
    ...EMPTY_FORM,
    publicationType: 'reference_manual',
    licenseInfo: 'Public Domain / Open Access'
  });
  const [uploadError, setUploadError] = useState('');
  const [uploading, setUploading] = useState(false);

  // Chunks Drawer / Modal
  const [chunksModal, setChunksModal] = useState({ open: false, loading: false, source: null, chunks: [], error: '' });

  // Delete Confirmation Modal
  const [confirmDelete, setConfirmDelete] = useState(null);
  const [deleting, setDeleting] = useState(false);

  // Evidence Retrieval & Benchmark State
  const [queryText, setQueryText] = useState('');
  const [topK, setTopK] = useState(5);
  const [retrievalMode, setRetrievalMode] = useState('vector');
  const [retrievalTopic, setRetrievalTopic] = useState('all');
  const [retrieving, setRetrieving] = useState(false);
  const [retrievalError, setRetrievalError] = useState('');
  const [retrievalData, setRetrievalData] = useState(null);

  const [evalData, setEvalData] = useState(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalError, setEvalError] = useState('');

  const loadIndexStatus = useCallback(async () => {
    try {
      const status = await fetchKnowledgeIndexStatus();
      setIndexStatus(status);
    } catch {
      setIndexStatus({ available: false, status: 'unavailable' });
    }
  }, []);

  const loadSources = useCallback(async () => {
    setLoading(true);
    setError('');
    setPersistenceError(false);
    try {
      const data = await fetchSources({
        search,
        publicationType: typeFilter,
        topic: topicFilter,
        ingestionStatus: ingestionFilter
      });
      setSources(data.sources || []);
      setAvailableTopics(data.availableTopics || []);
    } catch (err) {
      if (err.code === 'PERSISTENCE_UNAVAILABLE' || err.status === 503) {
        setPersistenceError(true);
      }
      setError(err.message || 'Unable to load medical sources.');
      setSources([]);
    } finally {
      setLoading(false);
    }
  }, [search, typeFilter, topicFilter, ingestionFilter]);

  const loadEvalReport = useCallback(async () => {
    try {
      const report = await fetchRetrievalEvaluation();
      setEvalData(report);
      setEvalError('');
    } catch {
      setEvalData(null);
    }
  }, []);

  useEffect(() => {
    loadSources();
    loadIndexStatus();
    loadEvalReport();
  }, [loadSources, loadIndexStatus, loadEvalReport]);

  function openAddModal() {
    setEditingId(null);
    setForm(EMPTY_FORM);
    setFormError('');
    setModalOpen(true);
  }

  function openUploadModal() {
    setUploadFile(null);
    setUploadForm({
      ...EMPTY_FORM,
      publicationType: 'reference_manual',
      licenseInfo: 'Public Domain / Open Access'
    });
    setUploadError('');
    setUploadModalOpen(true);
  }

  function openEditModal(src) {
    setEditingId(src.sourceId);
    setForm({
      title: src.title || '',
      organizationOrAuthor: src.organizationOrAuthor || '',
      url: src.url || '',
      publicationType: src.publicationType || 'guideline',
      topics: (src.topics || []).join(', '),
      publicationDate: src.publicationDate || '',
      licenseInfo: src.licenseInfo || '',
      version: src.version || '1.0',
      description: src.description || '',
      notes: src.notes || ''
    });
    setFormError('');
    setModalOpen(true);
  }

  async function handleSaveSource(e) {
    e.preventDefault();
    if (!form.title.trim()) {
      setFormError('Title is required.');
      return;
    }
    if (!form.organizationOrAuthor.trim()) {
      setFormError('Organization or author is required.');
      return;
    }
    if (!isValidWebUrl(form.url)) {
      setFormError('Please enter a valid http:// or https:// URL.');
      return;
    }

    setSaving(true);
    setFormError('');
    try {
      if (editingId) {
        await updateSourceRecord(editingId, form);
      } else {
        await createSourceRecord(form);
      }
      setModalOpen(false);
      await loadSources();
    } catch (err) {
      setFormError(err.message || 'Could not save reference source.');
    } finally {
      setSaving(false);
    }
  }

  async function handleUploadKnowledge(e) {
    e.preventDefault();
    if (!uploadFile) {
      setUploadError('Select a PDF, TXT, MD, or HTML document to ingest.');
      return;
    }
    if (!uploadForm.title.trim() || !uploadForm.organizationOrAuthor.trim()) {
      setUploadError('Title and Organization/Author are required.');
      return;
    }
    if (!isValidWebUrl(uploadForm.url)) {
      setUploadError('Please enter a valid canonical http:// or https:// source URL.');
      return;
    }

    setUploading(true);
    setUploadError('');
    setActionBanner('');
    try {
      const fd = new FormData();
      fd.append('document', uploadFile);
      Object.entries(uploadForm).forEach(([k, v]) => {
        if (v !== undefined && v !== null) fd.append(k, String(v));
      });
      const res = await uploadKnowledgeDocument(fd);
      setUploadModalOpen(false);
      setActionBanner(
        `Ingested "${res.source?.title}" (${res.ingestion?.chunkCount || 0} chunks indexed in FAISS).`
      );
      await Promise.all([loadSources(), loadIndexStatus()]);
    } catch (err) {
      setUploadError(err.message || 'Document upload and indexing failed.');
    } finally {
      setUploading(false);
    }
  }

  async function handleSeedCurated() {
    setSeeding(true);
    setError('');
    setActionBanner('');
    try {
      const res = await seedCuratedSources();
      setActionBanner(`Indexed ${res.seededCount} authoritative NLM MedlinePlus public-domain references into MongoDB & FAISS.`);
      await Promise.all([loadSources(), loadIndexStatus()]);
    } catch (err) {
      setError(err.message || 'Could not seed curated MedlinePlus sources.');
    } finally {
      setSeeding(false);
    }
  }

  async function handleRebuildIndex() {
    setRebuilding(true);
    setError('');
    setActionBanner('');
    try {
      const res = await rebuildKnowledgeIndex();
      setActionBanner(`Rebuilt FAISS vector index cleanly (${res.totalChunks || 0} chunks across ${res.totalSources || 0} sources).`);
      await loadIndexStatus();
    } catch (err) {
      setError(err.message || 'Index rebuild failed.');
    } finally {
      setRebuilding(false);
    }
  }

  async function handleReprocess(src) {
    setReprocessingId(src.sourceId);
    setError('');
    setActionBanner('');
    try {
      const res = await reprocessSourceRecord(src.sourceId);
      setActionBanner(`Re-indexed "${src.title}" (${res.chunkCount} chunks).`);
      await Promise.all([loadSources(), loadIndexStatus()]);
    } catch (err) {
      setError(err.message || 'Failed to reprocess source.');
      await loadSources();
    } finally {
      setReprocessingId(null);
    }
  }

  async function openChunksModal(src) {
    setChunksModal({ open: true, loading: true, source: src, chunks: [], error: '' });
    try {
      const data = await fetchSourceChunks(src.sourceId);
      setChunksModal({
        open: true,
        loading: false,
        source: data.source || src,
        chunks: data.chunks || [],
        error: ''
      });
    } catch (err) {
      setChunksModal({
        open: true,
        loading: false,
        source: src,
        chunks: [],
        error: err.message || 'Could not load indexed chunks.'
      });
    }
  }

  async function handleConfirmDelete() {
    if (!confirmDelete) return;
    setDeleting(true);
    setActionBanner('');
    try {
      await deleteSourceRecord(confirmDelete.sourceId);
      setActionBanner(`Deleted "${confirmDelete.title}" from MongoDB and removed its chunks from the FAISS vector index.`);
      setConfirmDelete(null);
      await Promise.all([loadSources(), loadIndexStatus()]);
    } catch (err) {
      setError(err.message || 'Could not delete source.');
    } finally {
      setDeleting(false);
    }
  }

  async function handleRetrieve(e, overrideQuery) {
    if (e) e.preventDefault();
    const activeQuery = (overrideQuery !== undefined ? overrideQuery : queryText).trim();
    if (overrideQuery !== undefined) setQueryText(overrideQuery);
    if (activeQuery.length < 2) {
      setRetrievalError('Enter at least 2 characters to search indexed medical evidence.');
      return;
    }

    setRetrieving(true);
    setRetrievalError('');
    try {
      const data = await retrieveKnowledgeEvidence({
        query: activeQuery,
        topK: Number(topK),
        mode: retrievalMode,
        topic: retrievalTopic
      });
      setRetrievalData(data);
    } catch (err) {
      setRetrievalError(err.message || 'Evidence retrieval failed.');
      setRetrievalData(null);
    } finally {
      setRetrieving(false);
    }
  }

  async function handleRunBenchmark() {
    setEvalLoading(true);
    setEvalError('');
    try {
      const report = await runRetrievalEvaluation();
      setEvalData(report);
    } catch (err) {
      setEvalError(err.message || 'Could not execute retrieval benchmark.');
    } finally {
      setEvalLoading(false);
    }
  }

  const dbOffline = persistenceError || (persistenceStatus && !persistenceStatus.connected);
  const ragOffline = indexStatus && !indexStatus.available;

  return (
    <div className="user-page-wrap">
      <div className="page-header ml-header-row">
        <div>
          <div className="page-eyebrow">STAGE 6 • EVIDENCE RETRIEVAL &amp; RAG KNOWLEDGE BASE</div>
          <h1>Medical Knowledge &amp; Sources</h1>
          <p>
            Ingest curated medical guidelines and lab reference documents into the local FAISS vector index, inspect traceable chunks, and search evidence passages without mixing patient report uploads.
          </p>
        </div>

        <div className="ml-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => { loadSources(); loadIndexStatus(); }}
            disabled={loading}
          >
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={openAddModal}
            disabled={dbOffline || !canManageSources}
            title={!canManageSources ? 'Researcher or Admin role required' : undefined}
          >
            <Plus size={15} />
            <span>Add URL Metadata</span>
          </button>
          <button
            type="button"
            className="btn-primary"
            onClick={openUploadModal}
            disabled={dbOffline || ragOffline || !canManageSources}
            title={!canManageSources ? 'Researcher or Admin role required' : undefined}
          >
            <UploadCloud size={15} />
            <span>Ingest Document</span>
          </button>
        </div>
      </div>

      {!canManageSources && (
        <div className="info-banner" role="status" style={{ marginBottom: 14 }}>
          Read-only view: adding, uploading, seeding, editing, deleting, or rebuilding shared RAG knowledge sources requires a <strong>Researcher</strong> or <strong>Admin</strong> account.
        </div>
      )}

      {/* Vector Index Status Strip */}
      <div className="rag-status-strip">
        <div className="rag-status-metrics">
          <div className="rag-stat-pill">
            <Database size={14} />
            <span>
              <strong>Vector Index:</strong>{' '}
              {ragOffline
                ? 'FastAPI RAG Unavailable'
                : `${indexStatus?.totalChunks ?? 0} chunks across ${indexStatus?.totalSources ?? 0} indexed sources`}
            </span>
          </div>
          <div className="rag-stat-pill">
            <Sparkles size={14} />
            <span><strong>Embedding:</strong> {indexStatus?.embeddingModel || 'BAAI/bge-small-en-v1.5'}</span>
          </div>
          {indexStatus?.integrity && (
            <div className="rag-stat-pill">
              <ShieldCheck size={14} />
              <span>
                <strong>FAISS Integrity:</strong>{' '}
                {indexStatus.integrity.ok ? 'Verified' : 'Needs Rebuild'}
              </span>
            </div>
          )}
        </div>

        <div className="rag-status-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={handleSeedCurated}
            disabled={seeding || dbOffline || ragOffline}
          >
            <BookOpenCheck size={14} />
            <span>{seeding ? 'Seeding MedlinePlus…' : 'Load Curated MedlinePlus Corpus'}</span>
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={handleRebuildIndex}
            disabled={rebuilding || dbOffline || ragOffline}
          >
            <RotateCw size={14} className={rebuilding ? 'spin' : ''} />
            <span>{rebuilding ? 'Rebuilding…' : 'Rebuild Index'}</span>
          </button>
        </div>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="rag-tabs-row" role="tablist" aria-label="Knowledge Base Views">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'library'}
          className={`rag-tab-btn ${activeTab === 'library' ? 'active' : ''}`}
          onClick={() => setActiveTab('library')}
        >
          <Layers size={15} />
          <span>Knowledge Library ({sources.length})</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'retrieve'}
          className={`rag-tab-btn ${activeTab === 'retrieve' ? 'active' : ''}`}
          onClick={() => setActiveTab('retrieve')}
        >
          <Search size={15} />
          <span>Evidence Retrieval &amp; Benchmark</span>
        </button>
      </div>

      {actionBanner && (
        <div className="rag-success-banner" role="status">
          <ShieldCheck size={16} />
          <span>{actionBanner}</span>
          <button type="button" className="btn-ghost" onClick={() => setActionBanner('')}><X size={14} /></button>
        </div>
      )}

      {dbOffline && (
        <div className="error-banner" role="alert" style={{ marginTop: 16 }}>
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>MongoDB Persistence Unavailable</strong>
              <p>{persistenceStatus?.message || error} Start MongoDB to store and index medical sources.</p>
            </div>
          </div>
        </div>
      )}

      {error && !dbOffline && (
        <div className="error-banner" role="alert" style={{ marginTop: 16 }}>
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>Knowledge Base Error</strong>
              <p>{error}</p>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'library' && (
        <div className="panel-card" style={{ marginTop: 16 }}>
          <div className="eda-toolbar">
            <div className="search-box">
              <Search size={14} />
              <input
                type="search"
                placeholder="Search title, author, topic…"
                value={search}
                onChange={e => setSearch(e.target.value)}
                aria-label="Search sources"
              />
            </div>

            <div className="filter-controls-row">
              <select
                className="select-input"
                value={typeFilter}
                onChange={e => setTypeFilter(e.target.value)}
                aria-label="Filter by publication type"
              >
                <option value="all">All Source Types</option>
                {Object.entries(PUB_TYPE_LABELS).map(([k, lbl]) => (
                  <option key={k} value={k}>{lbl}</option>
                ))}
              </select>

              <select
                className="select-input"
                value={topicFilter}
                onChange={e => setTopicFilter(e.target.value)}
                aria-label="Filter by topic"
              >
                <option value="all">All Topics</option>
                {availableTopics.map(t => (
                  <option key={t} value={t}>{t}</option>
                ))}
              </select>

              <select
                className="select-input"
                value={ingestionFilter}
                onChange={e => setIngestionFilter(e.target.value)}
                aria-label="Filter by indexing status"
              >
                <option value="all">All Indexing States</option>
                <option value="indexed">Indexed in FAISS</option>
                <option value="not_ingested">Metadata Only</option>
                <option value="failed">Failed</option>
              </select>
            </div>
          </div>

          {loading ? (
            <div className="loading-panel" style={{ marginTop: 0 }}>
              <div className="spinner" />
              <span>Loading knowledge library…</span>
            </div>
          ) : sources.length === 0 ? (
            <div className="empty-eval-card" style={{ marginTop: 0 }}>
              <BookOpenCheck size={28} />
              <h2>No Knowledge Sources Found</h2>
              <p>
                {search || typeFilter !== 'all' || topicFilter !== 'all' || ingestionFilter !== 'all'
                  ? 'No sources match your current filter criteria.'
                  : dbOffline
                    ? 'Connect MongoDB to store and index curated medical references.'
                    : 'Load the curated public-domain MedlinePlus corpus or ingest a PDF/TXT medical reference document to start building the local vector index.'}
              </p>
              {!dbOffline && (
                <div className="ml-actions" style={{ justifyContent: 'center', marginTop: 10 }}>
                  <button type="button" className="btn-secondary" onClick={handleSeedCurated} disabled={seeding || ragOffline}>
                    <BookOpenCheck size={15} />
                    <span>{seeding ? 'Loading…' : 'Load Curated MedlinePlus Corpus'}</span>
                  </button>
                  <button type="button" className="btn-primary" onClick={openUploadModal} disabled={ragOffline}>
                    <UploadCloud size={15} />
                    <span>Ingest First Document</span>
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="sources-list-grid">
              {sources.map(src => {
                const ingState = INGESTION_STATUS_META[src.ingestionStatus] || INGESTION_STATUS_META.not_ingested;
                return (
                  <article className="source-item-card" key={src.sourceId}>
                    <div className="source-card-top">
                      <div className="source-badges">
                        <span className="panel-badge blue">{PUB_TYPE_LABELS[src.publicationType] || src.publicationType}</span>
                        <span className={`status-chip ${ingState.cls}`}>{ingState.label}</span>
                        {src.chunkCount > 0 && (
                          <span className="panel-badge slate">{src.chunkCount} chunks</span>
                        )}
                      </div>
                      <div className="row-actions">
                        {src.chunkCount > 0 && (
                          <button type="button" className="btn-ghost" onClick={() => openChunksModal(src)}>
                            <FileText size={14} /> View Chunks
                          </button>
                        )}
                        {src.hasUploadedDocument && (
                          <button
                            type="button"
                            className="btn-ghost"
                            disabled={reprocessingId === src.sourceId || ragOffline}
                            onClick={() => handleReprocess(src)}
                          >
                            <RotateCw size={14} className={reprocessingId === src.sourceId ? 'spin' : ''} /> Reprocess
                          </button>
                        )}
                        <a
                          href={src.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="btn-ghost"
                          title="Open original URL"
                        >
                          <ExternalLink size={14} /> Open URL
                        </a>
                        <button type="button" className="btn-ghost" onClick={() => openEditModal(src)}>
                          <Pencil size={14} /> Edit
                        </button>
                        <button type="button" className="btn-ghost danger-ghost" onClick={() => setConfirmDelete(src)}>
                          <Trash2 size={14} /> Delete
                        </button>
                      </div>
                    </div>

                    <h3>{src.title}</h3>
                    <div className="source-meta-line">
                      <span><strong>Source / Author:</strong> {src.organizationOrAuthor}</span>
                      {src.licenseInfo && <span><strong>License:</strong> {src.licenseInfo}</span>}
                      {src.version && <span><strong>Version:</strong> {src.version}</span>}
                      <span><strong>Added:</strong> {formatAppDate(src.dateAdded, dateFormat)}</span>
                      {src.contentHash && (
                        <span title={`SHA-256: ${src.contentHash}`}>
                          <strong>SHA-256:</strong> <code>{src.contentHash.slice(0, 10)}…</code>
                        </span>
                      )}
                    </div>

                    {src.ingestionStatus === 'failed' && src.ingestionError && (
                      <div className="source-ingestion-error">
                        <AlertTriangle size={14} />
                        <span>{src.ingestionError}</span>
                      </div>
                    )}

                    {src.description && <p className="source-desc">{src.description}</p>}
                    {src.notes && <p className="source-notes"><strong>Notes:</strong> {src.notes}</p>}

                    {src.topics?.length > 0 && (
                      <div className="source-topics">
                        {src.topics.map(tag => (
                          <span key={tag} className="topic-tag">{tag}</span>
                        ))}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          )}
        </div>
      )}

      {activeTab === 'retrieve' && (
        <div className="rag-retrieve-layout" style={{ marginTop: 16 }}>
          <div className="panel-card">
            <div className="panel-head-row">
              <div>
                <div className="page-eyebrow">TRACEABLE PASSAGE RETRIEVAL</div>
                <h2>Search Indexed Evidence</h2>
              </div>
              <span className="panel-badge slate">{retrievalMode.toUpperCase()} MODE</span>
            </div>

            <form className="rag-search-form" onSubmit={handleRetrieve}>
              <div className="rag-search-input-row">
                <input
                  type="text"
                  className="rag-query-input"
                  placeholder="Enter a lab-test question or concept (e.g., 'low hemoglobin anemia causes')…"
                  value={queryText}
                  onChange={e => setQueryText(e.target.value)}
                  aria-label="Evidence retrieval query"
                />
                <button type="submit" className="btn-primary" disabled={retrieving || ragOffline}>
                  <Search size={15} />
                  <span>{retrieving ? 'Searching…' : 'Retrieve Passages'}</span>
                </button>
              </div>

              <div className="rag-search-controls">
                <label className="rag-control-inline">
                  <span>Mode</span>
                  <select className="select-input" value={retrievalMode} onChange={e => setRetrievalMode(e.target.value)}>
                    <option value="vector">Semantic Vector (FAISS)</option>
                    <option value="hybrid">Hybrid (RRF: FAISS + TF-IDF)</option>
                    <option value="keyword">Keyword Baseline (TF-IDF)</option>
                  </select>
                </label>
                <label className="rag-control-inline">
                  <span>Top K</span>
                  <select className="select-input" value={topK} onChange={e => setTopK(Number(e.target.value))}>
                    <option value={3}>Top 3</option>
                    <option value={5}>Top 5</option>
                    <option value={8}>Top 8</option>
                    <option value={10}>Top 10</option>
                  </select>
                </label>
                <label className="rag-control-inline">
                  <span>Topic</span>
                  <select className="select-input" value={retrievalTopic} onChange={e => setRetrievalTopic(e.target.value)}>
                    <option value="all">All Topics</option>
                    {availableTopics.map(t => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                </label>
              </div>
            </form>

            <div className="rag-sample-queries">
              <span className="rag-samples-label">Try sample queries:</span>
              {SAMPLE_QUERIES.map(sq => (
                <button
                  key={sq}
                  type="button"
                  className="sample-query-chip"
                  onClick={() => handleRetrieve(null, sq)}
                  disabled={retrieving || ragOffline}
                >
                  {sq.length > 52 ? `${sq.slice(0, 52)}…` : sq}
                </button>
              ))}
            </div>

            {retrievalError && (
              <div className="error-banner" role="alert" style={{ marginTop: 12 }}>
                <AlertTriangle size={16} />
                <span>{retrievalError}</span>
              </div>
            )}

            {retrievalData && (
              <div className="rag-results-section">
                <div className="rag-disclaimer-box">
                  <ShieldCheck size={15} />
                  <span>{retrievalData.scoreExplanation}</span>
                </div>

                {retrievalData.indexEmpty ? (
                  <div className="empty-eval-card" style={{ marginTop: 12 }}>
                    <Database size={24} />
                    <h3>Knowledge Index Is Empty</h3>
                    <p>{retrievalData.message}</p>
                    <button type="button" className="btn-primary" onClick={handleSeedCurated} disabled={seeding || dbOffline}>
                      <BookOpenCheck size={14} />
                      <span>{seeding ? 'Seeding…' : 'Load Curated MedlinePlus Corpus'}</span>
                    </button>
                  </div>
                ) : retrievalData.results.length === 0 ? (
                  <div className="empty-eval-card" style={{ marginTop: 12 }}>
                    <Search size={24} />
                    <h3>No Matching Passages</h3>
                    <p>{retrievalData.message || 'Try broadening your query or resetting the topic filter.'}</p>
                  </div>
                ) : (
                  <div className="rag-passages-list">
                    {retrievalData.results.map(item => (
                      <article key={item.chunkId} className="rag-passage-card">
                        <div className="rag-passage-head">
                          <div className="source-badges">
                            <span className="panel-badge blue">Rank #{item.rank}</span>
                            <span className="panel-badge slate">{item.source.title}</span>
                            {item.metadata.sectionTitle && (
                              <span className="topic-tag">Section: {item.metadata.sectionTitle}</span>
                            )}
                            {item.metadata.pageNumber && (
                              <span className="topic-tag">Page {item.metadata.pageNumber}</span>
                            )}
                          </div>
                          <div className="rag-score-badge" title={`Metric: ${item.scoreType}`}>
                            <strong>Score: {item.relevanceScore.toFixed(4)}</strong>
                            <small>{item.scoreType}</small>
                          </div>
                        </div>

                        <p className="rag-passage-text">{item.text}</p>

                        <div className="rag-passage-footer">
                          <span>
                            <strong>Organization:</strong> {item.source.organizationOrAuthor}
                          </span>
                          <span>
                            <strong>Chunk ID:</strong> <code>{item.chunkId}</code>
                          </span>
                          {item.source.licenseInfo && (
                            <span><strong>License:</strong> {item.source.licenseInfo}</span>
                          )}
                          <a href={item.source.url} target="_blank" rel="noopener noreferrer" className="rag-source-link">
                            <ExternalLink size={13} /> Canonical Source
                          </a>
                        </div>
                      </article>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Retrieval Benchmark Panel */}
          <div className="panel-card" style={{ marginTop: 16 }}>
            <div className="panel-head-row">
              <div>
                <div className="page-eyebrow">STAGE 6 BENCHMARK</div>
                <h2>Keyword vs. FAISS Vector vs. Hybrid Retrieval Evaluation</h2>
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={handleRunBenchmark}
                disabled={evalLoading || ragOffline}
              >
                <BarChart3 size={14} />
                <span>{evalLoading ? 'Evaluating…' : 'Run Retrieval Benchmark'}</span>
              </button>
            </div>

            {evalError && (
              <div className="error-banner" role="alert" style={{ marginTop: 10 }}>
                <AlertTriangle size={16} />
                <span>{evalError}</span>
              </div>
            )}

            {evalData ? (
              <div style={{ marginTop: 12 }}>
                <p className="rag-eval-subtitle">
                  Evaluated on {evalData.corpusStats?.numEvalQueries} curated lab-reference queries across{' '}
                  {evalData.corpusStats?.totalSources} public-domain MedlinePlus documents ({evalData.corpusStats?.totalChunks} indexed chunks) using{' '}
                  <code>{evalData.embeddingModel}</code>.
                </p>
                <div className="table-scroll-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Method</th>
                        <th>MRR</th>
                        <th>Precision@1</th>
                        <th>Precision@3</th>
                        <th>Precision@5</th>
                        <th>Recall@5</th>
                        <th>Hit Rate@1</th>
                        <th>Hit Rate@3</th>
                        <th>nDCG@5</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        ['keyword', 'Keyword Baseline (TF-IDF)'],
                        ['vector', `Semantic FAISS (${evalData.embeddingModel})`],
                        ['hybrid', 'Hybrid (RRF: FAISS + TF-IDF)']
                      ].map(([key, label]) => {
                        const row = evalData.comparison?.[key];
                        if (!row) return null;
                        return (
                          <tr key={key}>
                            <td><strong>{label}</strong></td>
                            <td>{row.mrr?.toFixed(4)}</td>
                            <td>{row['precision@1']?.toFixed(4)}</td>
                            <td>{row['precision@3']?.toFixed(4)}</td>
                            <td>{row['precision@5']?.toFixed(4)}</td>
                            <td>{row['recall@5']?.toFixed(4)}</td>
                            <td>{row['hitRate@1']?.toFixed(4)}</td>
                            <td>{row['hitRate@3']?.toFixed(4)}</td>
                            <td>{row['ndcg@5']?.toFixed(4)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : (
              <p style={{ marginTop: 8, color: 'var(--text-secondary)' }}>
                No saved retrieval evaluation report found yet. Click <strong>Run Retrieval Benchmark</strong> to compare TF-IDF keyword baseline vs. FAISS semantic vector vs. Hybrid RRF.
              </p>
            )}
          </div>
        </div>
      )}

      {/* Upload & Ingest Knowledge Document Modal */}
      {uploadModalOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Ingest Knowledge Document">
          <div className="modal-card">
            <div className="modal-head">
              <div>
                <div className="page-eyebrow">KNOWLEDGE BASE INGESTION</div>
                <h2>Upload &amp; Index Medical Reference</h2>
              </div>
              <button type="button" className="btn-ghost" onClick={() => setUploadModalOpen(false)}>
                <X size={16} />
              </button>
            </div>

            <form className="modal-form" onSubmit={handleUploadKnowledge}>
              {uploadError && <div className="error-banner" style={{ marginBottom: 12 }}>{uploadError}</div>}

              <label className="form-field" style={{ marginBottom: 10 }}>
                <span>Document File (PDF, TXT, MD, or HTML — max 15 MB) *</span>
                <input
                  type="file"
                  accept=".pdf,.txt,.md,.html,.htm,application/pdf,text/plain,text/markdown,text/html"
                  onChange={e => {
                    const picked = e.target.files?.[0] || null;
                    setUploadFile(picked);
                    if (picked && !uploadForm.title) {
                      setUploadForm(p => ({ ...p, title: picked.name.replace(/\.[^.]+$/, '') }));
                    }
                  }}
                />
              </label>

              <div className="form-grid-2">
                <label className="form-field">
                  <span>Source Title *</span>
                  <input
                    type="text"
                    required
                    value={uploadForm.title}
                    onChange={e => setUploadForm(p => ({ ...p, title: e.target.value }))}
                    placeholder="e.g., WHO Haemoglobin Thresholds"
                  />
                </label>

                <label className="form-field">
                  <span>Organization or Author *</span>
                  <input
                    type="text"
                    required
                    value={uploadForm.organizationOrAuthor}
                    onChange={e => setUploadForm(p => ({ ...p, organizationOrAuthor: e.target.value }))}
                    placeholder="e.g., MedlinePlus / WHO"
                  />
                </label>

                <label className="form-field">
                  <span>Canonical URL *</span>
                  <input
                    type="url"
                    required
                    value={uploadForm.url}
                    onChange={e => setUploadForm(p => ({ ...p, url: e.target.value }))}
                    placeholder="https://..."
                  />
                </label>

                <label className="form-field">
                  <span>Publication Type</span>
                  <select
                    value={uploadForm.publicationType}
                    onChange={e => setUploadForm(p => ({ ...p, publicationType: e.target.value }))}
                  >
                    {Object.entries(PUB_TYPE_LABELS).map(([k, lbl]) => (
                      <option key={k} value={k}>{lbl}</option>
                    ))}
                  </select>
                </label>

                <label className="form-field">
                  <span>Topics (comma-separated)</span>
                  <input
                    type="text"
                    value={uploadForm.topics}
                    onChange={e => setUploadForm(p => ({ ...p, topics: e.target.value }))}
                    placeholder="CBC, Hemoglobin, Anemia"
                  />
                </label>

                <label className="form-field">
                  <span>License / Provenance</span>
                  <input
                    type="text"
                    value={uploadForm.licenseInfo}
                    onChange={e => setUploadForm(p => ({ ...p, licenseInfo: e.target.value }))}
                    placeholder="e.g., Public Domain / CC-BY"
                  />
                </label>
              </div>

              <label className="form-field" style={{ marginTop: 10 }}>
                <span>Description</span>
                <textarea
                  rows={2}
                  value={uploadForm.description}
                  onChange={e => setUploadForm(p => ({ ...p, description: e.target.value }))}
                  placeholder="Scope and biomarkers covered by this document..."
                />
              </label>

              <div className="modal-footer">
                <button type="button" className="btn-secondary" onClick={() => setUploadModalOpen(false)} disabled={uploading}>
                  Cancel
                </button>
                <button type="submit" className="btn-primary" disabled={uploading}>
                  {uploading ? 'Extracting & Indexing…' : 'Upload & Index in FAISS'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Add / Edit Reference Modal */}
      {modalOpen && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={editingId ? 'Edit Reference' : 'Add Reference'}>
          <div className="modal-card">
            <div className="modal-head">
              <div>
                <div className="page-eyebrow">REFERENCE LIBRARY</div>
                <h2>{editingId ? 'Edit Reference Source' : 'Add Medical Reference URL'}</h2>
              </div>
              <button type="button" className="btn-ghost" onClick={() => setModalOpen(false)}>
                <X size={16} />
              </button>
            </div>

            <form className="modal-form" onSubmit={handleSaveSource}>
              {formError && <div className="error-banner" style={{ marginBottom: 12 }}>{formError}</div>}

              <div className="form-grid-2">
                <label className="form-field">
                  <span>Title *</span>
                  <input
                    type="text"
                    required
                    value={form.title}
                    onChange={e => setForm(p => ({ ...p, title: e.target.value }))}
                    placeholder="e.g., WHO Haemoglobin Concentrations for Diagnosis of Anaemia"
                  />
                </label>

                <label className="form-field">
                  <span>Organization or Author *</span>
                  <input
                    type="text"
                    required
                    value={form.organizationOrAuthor}
                    onChange={e => setForm(p => ({ ...p, organizationOrAuthor: e.target.value }))}
                    placeholder="e.g., World Health Organization"
                  />
                </label>

                <label className="form-field">
                  <span>URL (http:// or https://) *</span>
                  <input
                    type="url"
                    required
                    value={form.url}
                    onChange={e => setForm(p => ({ ...p, url: e.target.value }))}
                    placeholder="https://..."
                  />
                </label>

                <label className="form-field">
                  <span>Publication Type</span>
                  <select
                    value={form.publicationType}
                    onChange={e => setForm(p => ({ ...p, publicationType: e.target.value }))}
                  >
                    {Object.entries(PUB_TYPE_LABELS).map(([k, lbl]) => (
                      <option key={k} value={k}>{lbl}</option>
                    ))}
                  </select>
                </label>

                <label className="form-field">
                  <span>Topics / Tags (comma-separated)</span>
                  <input
                    type="text"
                    value={form.topics}
                    onChange={e => setForm(p => ({ ...p, topics: e.target.value }))}
                    placeholder="CBC, Hemoglobin, Iron Deficiency"
                  />
                </label>

                <label className="form-field">
                  <span>License / Version</span>
                  <input
                    type="text"
                    value={form.licenseInfo}
                    onChange={e => setForm(p => ({ ...p, licenseInfo: e.target.value }))}
                    placeholder="e.g., Public Domain"
                  />
                </label>
              </div>

              <label className="form-field" style={{ marginTop: 10 }}>
                <span>Description / Abstract</span>
                <textarea
                  rows={3}
                  value={form.description}
                  onChange={e => setForm(p => ({ ...p, description: e.target.value }))}
                  placeholder="Brief summary of scope and laboratory biomarkers covered..."
                />
              </label>

              <label className="form-field" style={{ marginTop: 10 }}>
                <span>Research Notes</span>
                <textarea
                  rows={2}
                  value={form.notes}
                  onChange={e => setForm(p => ({ ...p, notes: e.target.value }))}
                  placeholder="Internal notes on applicability or citation constraints..."
                />
              </label>

              <div className="modal-footer">
                <button type="button" className="btn-secondary" onClick={() => setModalOpen(false)} disabled={saving}>
                  Cancel
                </button>
                <button type="submit" className="btn-primary" disabled={saving}>
                  {saving ? 'Saving…' : editingId ? 'Save Changes' : 'Save Reference'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* View Chunks Modal */}
      {chunksModal.open && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Source Chunks">
          <div className="modal-card modal-lg">
            <div className="modal-head">
              <div>
                <div className="page-eyebrow">INDEXED PASSAGE CHUNKS</div>
                <h2>{chunksModal.source?.title}</h2>
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setChunksModal({ open: false, loading: false, source: null, chunks: [], error: '' })}
              >
                <X size={16} />
              </button>
            </div>

            {chunksModal.loading ? (
              <div className="loading-panel">
                <div className="spinner" />
                <span>Loading indexed chunks…</span>
              </div>
            ) : chunksModal.error ? (
              <div className="error-banner">{chunksModal.error}</div>
            ) : chunksModal.chunks.length === 0 ? (
              <p>No indexed chunks found for this source.</p>
            ) : (
              <div className="chunks-modal-list">
                {chunksModal.chunks.map(ch => (
                  <div key={ch.chunkId} className="chunk-preview-item">
                    <div className="chunk-preview-meta">
                      <span><strong>#{ch.chunkIndex + 1}</strong> • <code>{ch.chunkId}</code></span>
                      {ch.sectionTitle && <span>Section: <strong>{ch.sectionTitle}</strong></span>}
                      {ch.pageNumber && <span>Page {ch.pageNumber}</span>}
                    </div>
                    <p>{ch.text}</p>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {confirmDelete && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Delete Reference">
          <div className="modal-card modal-sm">
            <div className="modal-head">
              <h3>Delete Knowledge Source?</h3>
              <button type="button" className="btn-ghost" onClick={() => setConfirmDelete(null)}>
                <X size={16} />
              </button>
            </div>
            <p className="modal-confirm-text">
              Remove <strong>{confirmDelete.title}</strong>, its {confirmDelete.chunkCount || 0} stored chunks, and all matching FAISS vector index entries?
            </p>
            <div className="modal-footer">
              <button type="button" className="btn-secondary" onClick={() => setConfirmDelete(null)} disabled={deleting}>
                Cancel
              </button>
              <button type="button" className="btn-danger" onClick={handleConfirmDelete} disabled={deleting}>
                {deleting ? 'Deleting…' : 'Delete Source & Vectors'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
