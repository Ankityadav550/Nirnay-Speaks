import React from 'react';
import { Database, Layers, SlidersHorizontal, Target, AlertTriangle, Copy } from 'lucide-react';

export default function DatasetOverviewKpis({ overview, selectedSummary, loading }) {
  const cards = [
    {
      label: 'Total Datasets',
      value: overview ? overview.totalDatasets : '—',
      sub: 'Isolated research cohorts',
      icon: Database,
      tone: 'teal'
    },
    {
      label: 'Total Records Across Datasets',
      value: overview ? overview.totalRecords.toLocaleString() : '—',
      sub: 'Combined CSV rows indexed',
      icon: Layers,
      tone: 'blue'
    },
    {
      label: 'Selected Dataset Features',
      value: selectedSummary ? selectedSummary.featureCount : '—',
      sub: selectedSummary ? `${selectedSummary.columns} total columns (${selectedSummary.numericalFeatureCount} numeric)` : 'Select a dataset',
      icon: SlidersHorizontal,
      tone: 'indigo'
    },
    {
      label: 'Target Column',
      value: selectedSummary ? selectedSummary.target : '—',
      sub: selectedSummary ? `${selectedSummary.targetClassCount} distinct classes` : 'Target variable',
      icon: Target,
      tone: 'teal'
    },
    {
      label: 'Missing Values',
      value: selectedSummary ? selectedSummary.missingValues.toLocaleString() : '—',
      sub: selectedSummary ? (selectedSummary.missingValues === 0 ? '0.0% missing cells' : 'Cells requiring imputation') : 'Selected dataset',
      icon: AlertTriangle,
      tone: selectedSummary?.missingValues > 0 ? 'amber' : 'emerald'
    },
    {
      label: 'Duplicate Records',
      value: selectedSummary ? selectedSummary.duplicateRecords.toLocaleString() : '—',
      sub: selectedSummary ? `${selectedSummary.duplicatePct}% of ${selectedSummary.rows.toLocaleString()} rows` : 'Exact row duplicates',
      icon: Copy,
      tone: selectedSummary?.duplicateRecords > 0 ? 'amber' : 'blue'
    }
  ];

  return (
    <section aria-label="Dataset Overview KPIs">
      <div className="kpi-grid">
        {cards.map(card => {
          const Icon = card.icon;
          return (
            <div className="kpi-card" key={card.label}>
              <div className="kpi-top">
                <span className="kpi-label">{card.label}</span>
                <span className={`kpi-icon ${card.tone}`}>
                  <Icon size={16} />
                </span>
              </div>
              <div className="kpi-value">{loading && card.value === '—' ? '…' : card.value}</div>
              <div className="kpi-sub">{card.sub}</div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
