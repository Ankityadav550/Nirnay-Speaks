import React from 'react';
import { Microscope, AlertCircle } from 'lucide-react';

export default function CbcSpotlight({ analysis, selectedFeature, onInspectFeature }) {
  const specific = analysis?.specificAnalysis;
  if (!specific || analysis?.overview?.id !== 'cbc') {
    return null;
  }

  return (
    <section className="section-block cbc-spotlight" aria-label="CBC Primary Dataset Analysis">
      <div className="section-header">
        <div className="cbc-title-wrap">
          <div className="cbc-icon">
            <Microscope size={20} />
          </div>
          <div>
            <div className="cbc-eyebrow">PRIMARY LABORATORY DATASET SPOTLIGHT</div>
            <h2>Complete Blood Count (CBC) Cohort Analysis</h2>
            <p>
              Core hematology panel powering Stage 3–6 lab report extraction, uncertainty scoring, and evidence-grounded interpretation.
            </p>
          </div>
        </div>
        <span className="role-badge primary">Primary Research Dataset</span>
      </div>

      <div className="cbc-kpi-strip">
        <div className="cbc-kpi">
          <span>Total Records</span>
          <strong>{specific.totalRecords.toLocaleString()}</strong>
        </div>
        <div className="cbc-kpi">
          <span>Numerical Features</span>
          <strong>{specific.totalNumericalFeatures}</strong>
        </div>
        <div className="cbc-kpi">
          <span>Diagnosis Classes</span>
          <strong>{specific.numberOfTargetClasses}</strong>
        </div>
        <div className="cbc-kpi">
          <span>Duplicate Records</span>
          <strong className={specific.duplicateRecords > 0 ? 'text-amber' : ''}>
            {specific.duplicateRecords.toLocaleString()}
          </strong>
        </div>
        <div className="cbc-kpi">
          <span>Missing Values</span>
          <strong>{specific.missingValues.toLocaleString()}</strong>
        </div>
      </div>

      {specific.duplicateRecords > 0 && (
        <div className="research-callout">
          <AlertCircle size={16} />
          <span>
            <strong>Data Quality Note:</strong> {specific.duplicateRecords} exact duplicate rows detected in{' '}
            <code className="inline-code">diagnosed_cbc_data_v4.csv</code>. Deduplication and leakage-aware train/test splitting should be applied before model evaluation.
          </span>
        </div>
      )}

      <div className="cbc-two-col">
        {/* Diagnosis Class Percentages */}
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Diagnosis Class Breakdown</h3>
              <p>Exact counts and dataset share for all {specific.numberOfTargetClasses} CBC labels</p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th>Diagnosis Class</th>
                  <th className="num">Records</th>
                  <th className="num">Share (%)</th>
                </tr>
              </thead>
              <tbody>
                {specific.classDistribution.map(cls => (
                  <tr key={cls.label}>
                    <td className="font-medium">{cls.label}</td>
                    <td className="num mono">{cls.count.toLocaleString()}</td>
                    <td className="num mono">
                      <span className="pct-pill">{cls.percentage.toFixed(2)}%</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Per-class Mean Biomarkers */}
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Mean Biomarker Profile by Diagnosis</h3>
              <p>Class-conditional means for key CBC parameters</p>
            </div>
          </div>
          <div className="table-scroll">
            <table className="data-table compact">
              <thead>
                <tr>
                  <th>Diagnosis</th>
                  {specific.keyBiomarkers.map(marker => (
                    <th key={marker} className="num">{marker}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {specific.perClassMeans.map(row => (
                  <tr key={row.diagnosis}>
                    <td className="font-medium">{row.diagnosis}</td>
                    {specific.keyBiomarkers.map(marker => (
                      <td key={marker} className="num mono">
                        {row.means[marker] !== null ? row.means[marker] : '—'}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* CBC Parameters Card Grid */}
      <div className="panel-card" style={{ marginTop: 18 }}>
        <div className="panel-head">
          <div>
            <h3>CBC Parameter Statistics</h3>
            <p>Click any parameter card to inspect its frequency distribution histogram above</p>
          </div>
          <span className="panel-badge teal">{specific.cbcParameters.length} Parameters Verified</span>
        </div>

        <div className="cbc-param-grid">
          {specific.cbcParameters.map(param => {
            const isActive = selectedFeature === param.column;
            return (
              <button
                key={param.column}
                type="button"
                className={`cbc-param-card ${isActive ? 'active' : ''}`}
                onClick={() => onInspectFeature(param.column)}
              >
                <div className="cbc-param-top">
                  <span className="cbc-param-code">{param.column}</span>
                  <span className="cbc-param-unit">{param.unit}</span>
                </div>
                <div className="cbc-param-name">{param.fullName}</div>
                <div className="cbc-param-stats">
                  <div>
                    <span>Mean ± SD</span>
                    <strong>{param.mean} ± {param.std}</strong>
                  </div>
                  <div>
                    <span>Median</span>
                    <strong>{param.median}</strong>
                  </div>
                  <div>
                    <span>Range</span>
                    <strong>{param.min} – {param.max}</strong>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
