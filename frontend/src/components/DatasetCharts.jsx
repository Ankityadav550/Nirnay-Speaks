import React, { useMemo } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  Legend
} from 'recharts';

const CLASS_COLORS = [
  '#0d9488',
  '#2563eb',
  '#0284c7',
  '#14b8a6',
  '#3b82f6',
  '#0f766e',
  '#1d4ed8',
  '#38bdf8',
  '#6366f1'
];

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  const row = payload[0]?.payload;
  return (
    <div className="chart-tooltip">
      <div className="tooltip-title">{row?.fullLabel || label}</div>
      {payload.map((entry, idx) => (
        <div key={idx} className="tooltip-row">
          <span className="tooltip-dot" style={{ background: entry.color || '#0d9488' }} />
          <span>{entry.name}:</span>
          <strong>
            {typeof entry.value === 'number' ? entry.value.toLocaleString() : entry.value}
            {row?.percentage !== undefined && entry.dataKey === 'count' ? ` (${row.percentage}%)` : ''}
          </strong>
        </div>
      ))}
    </div>
  );
}

export default function DatasetCharts({
  overview,
  analysis,
  selectedFeature,
  onSelectFeature
}) {
  const targetData = useMemo(() => {
    const classes = analysis?.targetDistribution?.classes || [];
    return classes.map((cls, index) => ({
      ...cls,
      fullLabel: cls.label,
      shortLabel: cls.label.length > 26 ? `${cls.label.slice(0, 24)}…` : cls.label,
      fill: CLASS_COLORS[index % CLASS_COLORS.length]
    }));
  }, [analysis]);

  const featureStatsList = useMemo(() => {
    return (analysis?.numericStats || []).filter(stat => !stat.isTarget);
  }, [analysis]);

  const activeFeatureStat = useMemo(() => {
    if (!featureStatsList.length) return null;
    return featureStatsList.find(f => f.column === selectedFeature) || featureStatsList[0];
  }, [featureStatsList, selectedFeature]);

  const portfolioSummaryData = useMemo(() => {
    const list = overview?.datasets || [];
    return list
      .filter(d => d.available)
      .map(d => ({
        name: d.id.toUpperCase(),
        fullLabel: d.title,
        Records: d.rows,
        Features: d.featureCount,
        Duplicates: d.duplicateRecords
      }));
  }, [overview]);

  const targetDist = analysis?.targetDistribution;
  const imbalanceTone = targetDist?.imbalanceLevel === 'Severe Imbalance'
    ? 'warn'
    : targetDist?.imbalanceLevel === 'Moderate Imbalance'
      ? 'info'
      : 'ok';

  return (
    <section className="section-block" aria-label="Interactive Visualizations">
      <div className="section-header">
        <div>
          <h2>Exploratory Visualizations</h2>
          <p>Interactive distributions computed dynamically from the bundled CSV files for {analysis?.overview?.title}.</p>
        </div>
      </div>

      <div className="charts-grid-2">
        {/* 1. Target Distribution Bar Chart */}
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Target Class Distribution</h3>
              <p>
                Column <code className="inline-code">{targetDist?.targetColumn}</code> across{' '}
                {targetDist?.classCount || 0} classes ({targetDist?.totalRows?.toLocaleString() || 0} rows)
              </p>
            </div>
            <span className="panel-badge blue">{targetDist?.classCount || 0} Classes</span>
          </div>

          {targetData.length === 0 ? (
            <div className="empty-chart">No target distribution data available.</div>
          ) : (
            <div className="chart-box" style={{ height: Math.max(260, targetData.length * 36) }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={targetData}
                  layout="vertical"
                  margin={{ top: 8, right: 28, left: 10, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                  <XAxis type="number" tick={{ fontSize: 11, fill: '#64748b' }} />
                  <YAxis
                    type="category"
                    dataKey="shortLabel"
                    width={165}
                    tick={{ fontSize: 11, fill: '#334155' }}
                  />
                  <Tooltip content={<CustomTooltip />} />
                  <Bar dataKey="count" name="Records" radius={[0, 6, 6, 0]} maxBarSize={24}>
                    {targetData.map((entry, idx) => (
                      <Cell key={entry.label} fill={entry.fill || CLASS_COLORS[idx % CLASS_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* 2. Class Imbalance Visualization */}
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Class Imbalance Profile</h3>
              <p>Relative class proportions and majority-to-minority skew</p>
            </div>
            <span className={`panel-badge ${imbalanceTone}`}>{targetDist?.imbalanceLevel || '—'}</span>
          </div>

          {targetDist && targetData.length > 0 ? (
            <div className="imbalance-body">
              <div className="imbalance-kpis">
                <div className="mini-stat">
                  <span>Imbalance Ratio</span>
                  <strong>{targetDist.imbalanceRatio ? `${targetDist.imbalanceRatio} : 1` : '—'}</strong>
                </div>
                <div className="mini-stat">
                  <span>Majority Share</span>
                  <strong>{targetDist.majorityClass?.percentage}%</strong>
                  <small title={targetDist.majorityClass?.label}>{targetDist.majorityClass?.label}</small>
                </div>
                <div className="mini-stat">
                  <span>Minority Share</span>
                  <strong>{targetDist.minorityClass?.percentage}%</strong>
                  <small title={targetDist.minorityClass?.label}>{targetDist.minorityClass?.label}</small>
                </div>
              </div>

              <div className="stacked-share-wrap" aria-label="Proportional class share bar">
                <div className="stacked-share-bar">
                  {targetData.map((cls, idx) => (
                    <div
                      key={cls.label}
                      className="stacked-segment"
                      style={{
                        width: `${Math.max(cls.percentage, 1.2)}%`,
                        background: CLASS_COLORS[idx % CLASS_COLORS.length]
                      }}
                      title={`${cls.label}: ${cls.count.toLocaleString()} (${cls.percentage}%)`}
                    />
                  ))}
                </div>
              </div>

              <div className="imbalance-list">
                {targetData.map((cls, idx) => (
                  <div className="imbalance-row" key={cls.label}>
                    <div className="imbalance-row-label">
                      <span
                        className="legend-swatch"
                        style={{ background: CLASS_COLORS[idx % CLASS_COLORS.length] }}
                      />
                      <span className="imbalance-class-name" title={cls.label}>{cls.label}</span>
                    </div>
                    <div className="imbalance-bar-track">
                      <div
                        className="imbalance-bar-fill"
                        style={{
                          width: `${cls.percentage}%`,
                          background: CLASS_COLORS[idx % CLASS_COLORS.length]
                        }}
                      />
                    </div>
                    <div className="imbalance-row-val">
                      <strong>{cls.percentage}%</strong>
                      <span>({cls.count.toLocaleString()})</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="empty-chart">No class imbalance data available.</div>
          )}
        </div>
      </div>

      <div className="charts-grid-2" style={{ marginTop: 18 }}>
        {/* 3. Numerical Feature Distribution Chart */}
        <div className="panel-card">
          <div className="panel-head wrap-head">
            <div>
              <h3>Numerical Feature Distribution</h3>
              <p>Binned frequency histogram for continuous and discrete features</p>
            </div>
            {featureStatsList.length > 0 && (
              <div className="feature-select-wrap">
                <label htmlFor="feature-select" className="sr-only">Select numerical feature</label>
                <select
                  id="feature-select"
                  className="select-input"
                  value={activeFeatureStat?.column || ''}
                  onChange={e => onSelectFeature(e.target.value)}
                >
                  {featureStatsList.map(stat => (
                    <option key={stat.column} value={stat.column}>
                      {stat.column}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {featureStatsList.length > 0 && (
            <div className="quick-feature-pills">
              {featureStatsList.slice(0, 10).map(stat => (
                <button
                  key={stat.column}
                  type="button"
                  className={`feature-pill ${activeFeatureStat?.column === stat.column ? 'active' : ''}`}
                  onClick={() => onSelectFeature(stat.column)}
                >
                  {stat.column}
                </button>
              ))}
            </div>
          )}

          {activeFeatureStat ? (
            <>
              <div className="feature-stat-strip">
                <div><span>Mean</span><strong>{activeFeatureStat.mean}</strong></div>
                <div><span>Median</span><strong>{activeFeatureStat.median}</strong></div>
                <div><span>Std Dev</span><strong>{activeFeatureStat.std}</strong></div>
                <div><span>Min – Max</span><strong>{activeFeatureStat.min} – {activeFeatureStat.max}</strong></div>
                <div><span>IQR</span><strong>{activeFeatureStat.iqr}</strong></div>
              </div>
              <div className="chart-box" style={{ height: 245 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={activeFeatureStat.bins}
                    margin={{ top: 10, right: 16, left: 0, bottom: 26 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis
                      dataKey="rangeLabel"
                      tick={{ fontSize: 10, fill: '#64748b' }}
                      angle={-25}
                      textAnchor="end"
                      interval={0}
                      height={50}
                    />
                    <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                    <Tooltip content={<CustomTooltip />} />
                    <Bar dataKey="count" name="Frequency" fill="#0d9488" radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <div className="empty-chart">No numerical features available in this dataset.</div>
          )}
        </div>

        {/* 4. Dataset Summary Visualization */}
        <div className="panel-card">
          <div className="panel-head">
            <div>
              <h3>Cross-Dataset Scale &amp; Quality Summary</h3>
              <p>Comparison of total records, feature dimensionality, and duplicate rows across cohorts</p>
            </div>
            <span className="panel-badge teal">3 Cohorts</span>
          </div>

          {portfolioSummaryData.length > 0 ? (
            <>
              <div className="chart-box" style={{ height: 250 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={portfolioSummaryData}
                    margin={{ top: 12, right: 20, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#334155', fontWeight: 600 }} />
                    <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                    <Tooltip content={<CustomTooltip />} />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="Records" fill="#2563eb" radius={[5, 5, 0, 0]} maxBarSize={42} />
                    <Bar dataKey="Features" fill="#0d9488" radius={[5, 5, 0, 0]} maxBarSize={42} />
                    <Bar dataKey="Duplicates" fill="#f59e0b" radius={[5, 5, 0, 0]} maxBarSize={42} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="summary-footnote">
                Each cohort is analyzed independently to preserve clinical domain boundaries and feature semantics.
              </div>
            </>
          ) : (
            <div className="empty-chart">Dataset portfolio summary unavailable.</div>
          )}
        </div>
      </div>
    </section>
  );
}
