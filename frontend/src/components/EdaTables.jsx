import React, { useMemo, useState } from 'react';
import { Search } from 'lucide-react';

export default function EdaTables({ analysis }) {
  const [activeTab, setActiveTab] = useState('columns');
  const [query, setQuery] = useState('');

  const columns = analysis?.columns || [];
  const numericStats = analysis?.numericStats || [];
  const preview = analysis?.preview || [];
  const columnNames = analysis?.overview?.columnNames || [];

  const filteredColumns = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return columns;
    return columns.filter(
      c => c.name.toLowerCase().includes(q) || c.dataType.toLowerCase().includes(q)
    );
  }, [columns, query]);

  const filteredStats = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return numericStats;
    return numericStats.filter(s => s.column.toLowerCase().includes(q));
  }, [numericStats, query]);

  return (
    <section className="section-block" aria-label="Exploratory Data Analysis Tables">
      <div className="panel-card">
        <div className="eda-toolbar">
          <div className="eda-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'columns'}
              className={`eda-tab ${activeTab === 'columns' ? 'active' : ''}`}
              onClick={() => setActiveTab('columns')}
            >
              Column Schema ({columns.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'stats'}
              className={`eda-tab ${activeTab === 'stats' ? 'active' : ''}`}
              onClick={() => setActiveTab('stats')}
            >
              Descriptive Statistics ({numericStats.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'preview'}
              className={`eda-tab ${activeTab === 'preview' ? 'active' : ''}`}
              onClick={() => setActiveTab('preview')}
            >
              Sample Rows ({preview.length})
            </button>
          </div>

          {activeTab !== 'preview' && (
            <div className="search-box">
              <Search size={14} />
              <input
                type="search"
                placeholder="Filter columns…"
                value={query}
                onChange={e => setQuery(e.target.value)}
                aria-label="Filter columns"
              />
            </div>
          )}
        </div>

        {activeTab === 'columns' && (
          <div className="table-scroll">
            {filteredColumns.length === 0 ? (
              <div className="empty-table">No columns match "{query}".</div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Column Name</th>
                    <th>Role</th>
                    <th>Data Type</th>
                    <th className="num">Missing</th>
                    <th className="num">Unique Values</th>
                    <th>Sample Values</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredColumns.map(col => (
                    <tr key={col.name}>
                      <td className="font-medium mono">{col.name}</td>
                      <td>
                        {col.isTarget ? (
                          <span className="role-tag target">Target</span>
                        ) : (
                          <span className="role-tag feature">Feature</span>
                        )}
                      </td>
                      <td>
                        <span className={`type-badge ${col.isNumeric ? 'numeric' : 'categorical'}`}>
                          {col.dataType}
                        </span>
                      </td>
                      <td className="num mono">
                        {col.missingCount} ({col.missingPct}%)
                      </td>
                      <td className="num mono">{col.uniqueCount.toLocaleString()}</td>
                      <td className="samples-cell">
                        {col.sampleValues.length ? col.sampleValues.join(', ') : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        {activeTab === 'stats' && (
          <div className="table-scroll">
            {filteredStats.length === 0 ? (
              <div className="empty-table">No numerical columns match "{query}".</div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th className="num">Count</th>
                    <th className="num">Mean</th>
                    <th className="num">Std Dev</th>
                    <th className="num">Min</th>
                    <th className="num">25%</th>
                    <th className="num">Median</th>
                    <th className="num">75%</th>
                    <th className="num">Max</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredStats.map(stat => (
                    <tr key={stat.column}>
                      <td className="font-medium mono">
                        {stat.column}
                        {stat.isTarget && <span className="inline-target-tag">Target</span>}
                      </td>
                      <td className="num mono">{stat.count.toLocaleString()}</td>
                      <td className="num mono">{stat.mean}</td>
                      <td className="num mono">{stat.std}</td>
                      <td className="num mono">{stat.min}</td>
                      <td className="num mono">{stat.q25}</td>
                      <td className="num mono">{stat.median}</td>
                      <td className="num mono">{stat.q75}</td>
                      <td className="num mono">{stat.max}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}

        {activeTab === 'preview' && (
          <div className="table-scroll">
            {preview.length === 0 ? (
              <div className="empty-table">No sample rows available.</div>
            ) : (
              <table className="data-table compact">
                <thead>
                  <tr>
                    <th>#</th>
                    {columnNames.map(col => (
                      <th key={col} className="mono">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {preview.map((row, idx) => (
                    <tr key={idx}>
                      <td className="mono muted">{idx + 1}</td>
                      {columnNames.map(col => (
                        <td key={col} className="mono">{row[col]}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
