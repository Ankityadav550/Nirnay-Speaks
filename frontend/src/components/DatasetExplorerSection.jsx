import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';
import DatasetOverviewKpis from './DatasetOverviewKpis';
import DatasetCards from './DatasetCards';
import DatasetCharts from './DatasetCharts';
import CbcSpotlight from './CbcSpotlight';
import EdaTables from './EdaTables';
import { fetchDatasetsOverview, fetchDatasetAnalysis } from '../api/datasetsApi';

export default function DatasetExplorerSection({ onDatasetTitleChange }) {
  const [overview, setOverview] = useState(null);
  const [selectedId, setSelectedId] = useState('cbc');
  const [analysis, setAnalysis] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState('');
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [loadingAnalysis, setLoadingAnalysis] = useState(true);
  const [error, setError] = useState('');

  const loadOverviewAndInitial = useCallback(async (targetId) => {
    setLoadingOverview(true);
    setError('');
    try {
      const ov = await fetchDatasetsOverview();
      setOverview(ov);

      const firstAvailable = ov.datasets?.find(d => d.id === targetId && d.available)?.id
        || ov.datasets?.find(d => d.available)?.id
        || ov.primaryDatasetId
        || 'cbc';

      setSelectedId(firstAvailable);
      return firstAvailable;
    } catch (err) {
      setError(err.message || 'Unable to load dataset overview from the API server.');
      return null;
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  const loadAnalysis = useCallback(async (datasetId) => {
    if (!datasetId) return;
    setLoadingAnalysis(true);
    setError('');
    try {
      const data = await fetchDatasetAnalysis(datasetId);
      setAnalysis(data);
      const firstNumeric = (data.numericStats || []).find(s => !s.isTarget)?.column || '';
      setSelectedFeature(prev => {
        const exists = (data.numericStats || []).some(s => !s.isTarget && s.column === prev);
        return exists ? prev : firstNumeric;
      });
    } catch (err) {
      setError(err.message || `Failed to load analysis for dataset "${datasetId}".`);
      setAnalysis(null);
    } finally {
      setLoadingAnalysis(false);
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    loadOverviewAndInitial('cbc').then(id => {
      if (mounted && id) {
        loadAnalysis(id);
      } else if (mounted) {
        setLoadingAnalysis(false);
      }
    });
    return () => {
      mounted = false;
    };
  }, [loadOverviewAndInitial, loadAnalysis]);

  const selectedSummary = useMemo(() => {
    return analysis?.overview || overview?.datasets?.find(d => d.id === selectedId) || null;
  }, [analysis, overview, selectedId]);

  useEffect(() => {
    if (onDatasetTitleChange) {
      onDatasetTitleChange(selectedSummary?.title || '');
    }
  }, [selectedSummary, onDatasetTitleChange]);

  function handleSelectDataset(id) {
    if (id === selectedId && analysis) return;
    setSelectedId(id);
    loadAnalysis(id);
  }

  async function handleRefresh() {
    const id = await loadOverviewAndInitial(selectedId);
    if (id) {
      await loadAnalysis(id);
    }
  }

  return (
    <div>
      <div className="page-header ml-header-row">
        <div>
          <div className="page-eyebrow">STAGE 2 · EXPLORATORY DATA ANALYSIS</div>
          <h2>Dataset Explorer</h2>
          <p>
            Inspect cohort completeness, feature distributions, class imbalance, and laboratory biomarkers across the bundled research CSV datasets.
          </p>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={handleRefresh}
          disabled={loadingOverview || loadingAnalysis}
        >
          <RefreshCw size={14} className={loadingOverview || loadingAnalysis ? 'spin' : ''} />
          <span>Refresh Datasets</span>
        </button>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <div className="error-banner-left">
            <AlertTriangle size={18} />
            <div>
              <strong>Dataset API Connection Issue</strong>
              <p>{error}</p>
            </div>
          </div>
          <button type="button" className="btn-secondary" onClick={handleRefresh}>
            <RefreshCw size={14} /> Retry
          </button>
        </div>
      )}

      <DatasetOverviewKpis
        overview={overview}
        selectedSummary={selectedSummary}
        loading={loadingOverview}
      />

      {overview?.datasets?.length > 0 ? (
        <DatasetCards
          datasets={overview.datasets}
          selectedId={selectedId}
          onSelect={handleSelectDataset}
        />
      ) : !loadingOverview && !error ? (
        <div className="empty-state-card">No datasets were found in the server repository.</div>
      ) : null}

      {loadingAnalysis ? (
        <div className="loading-panel" aria-busy="true">
          <div className="spinner" />
          <span>Computing exploratory statistics and distributions for {selectedSummary?.title || selectedId}…</span>
        </div>
      ) : analysis ? (
        <>
          <CbcSpotlight
            analysis={analysis}
            selectedFeature={selectedFeature}
            onInspectFeature={col => setSelectedFeature(col)}
          />

          <DatasetCharts
            overview={overview}
            analysis={analysis}
            selectedFeature={selectedFeature}
            onSelectFeature={setSelectedFeature}
          />

          <EdaTables analysis={analysis} />
        </>
      ) : null}
    </div>
  );
}
