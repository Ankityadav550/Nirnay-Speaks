import React from 'react';
import { Database, CheckCircle2, ArrowRight } from 'lucide-react';

export default function DatasetCards({ datasets, selectedId, onSelect }) {
  if (!datasets?.length) {
    return null;
  }

  return (
    <section className="section-block" aria-label="Dataset Selection">
      <div className="section-header">
        <div>
          <h2>Dataset Selection</h2>
          <p>Select an individual research dataset below to inspect its schema, quality profile, and statistical distributions. Datasets remain strictly separated.</p>
        </div>
        <span className="section-meta-badge">{datasets.length} Local CSV Cohorts</span>
      </div>

      <div className="dataset-cards-grid">
        {datasets.map(ds => {
          const isSelected = ds.id === selectedId;
          const isUnavailable = ds.available === false;

          return (
            <button
              key={ds.id}
              type="button"
              className={`dataset-select-card ${isSelected ? 'selected' : ''} ${ds.isPrimary ? 'primary-card' : ''}`}
              onClick={() => !isUnavailable && onSelect(ds.id)}
              disabled={isUnavailable}
            >
              <div className="ds-card-head">
                <div className="ds-card-icon">
                  <Database size={17} />
                </div>
                <span className={`role-badge ${ds.isPrimary ? 'primary' : 'secondary'}`}>
                  {ds.badge || (ds.isPrimary ? 'Primary Dataset' : 'Secondary Dataset')}
                </span>
              </div>

              <div className="ds-card-body">
                <h3>{ds.title}</h3>
                <p>{ds.shortDescription || ds.focus}</p>
              </div>

              <div className="ds-card-metrics">
                <div>
                  <span className="ds-metric-val">{ds.rows.toLocaleString()}</span>
                  <span className="ds-metric-lbl">Rows</span>
                </div>
                <div>
                  <span className="ds-metric-val">{ds.columns}</span>
                  <span className="ds-metric-lbl">Columns</span>
                </div>
                <div>
                  <span className="ds-metric-val mono">{ds.target}</span>
                  <span className="ds-metric-lbl">Target</span>
                </div>
              </div>

              {isUnavailable ? (
                <div className="ds-card-error">{ds.error || 'Dataset unavailable'}</div>
              ) : (
                <div className="ds-card-footer">
                  <span>{ds.filename}</span>
                  <span className="ds-card-action">
                    {isSelected ? (
                      <>
                        <CheckCircle2 size={14} /> Active
                      </>
                    ) : (
                      <>
                        Inspect <ArrowRight size={14} />
                      </>
                    )}
                  </span>
                </div>
              )}
            </button>
          );
        })}
      </div>
    </section>
  );
}
