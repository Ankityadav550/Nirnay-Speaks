import React, { useState } from 'react';
import { ChevronDown, ChevronUp, MessageCircle, ShieldAlert } from 'lucide-react';
import { buildPatientSummary } from '../utils/patientSummary';

export default function PatientReportSummary({ report, onOpenChat }) {
  const [showDetails, setShowDetails] = useState(false);
  if (!report?.confirmedByUser) return null;

  const summary = buildPatientSummary(report);

  return (
    <section className="patient-summary-card" aria-label="Your report explained simply">
      <div className="patient-summary-header">
        <div>
          <div className="page-eyebrow">YOUR REPORT, EXPLAINED SIMPLY</div>
          <h3>My Report at a Glance</h3>
        </div>
        <span className="status-chip ready">Confirmed results</span>
      </div>

      <div className="patient-summary-overview">
        {summary.overview.map((sentence, index) => <p key={index}>{sentence}</p>)}
      </div>

      {summary.attention.length > 0 && (
        <div className="patient-summary-section">
          <h4>What needs attention?</h4>
          <div className="patient-attention-list">
            {summary.attention.map((finding, index) => (
              <article className="patient-attention-card" key={`${finding.testName}-${index}`}>
                <strong>{finding.plainName}</strong>
                <p><b>What we noticed:</b> {finding.value}. {finding.meaning}</p>
                <p><b>Why it matters:</b> {finding.matter}</p>
                <p><b>What you can do next:</b> {finding.next}</p>
              </article>
            ))}
          </div>
        </div>
      )}

      {summary.reassuring.length > 0 && (
        <div className="patient-summary-section patient-reassuring">
          <h4>What looks reassuring?</h4>
          <p>
            Several of these measurements are within the ranges supplied by the laboratory:
            {' '}{summary.reassuring.slice(0, 3).map(item => `${item.plainName} (${item.value})`).join(', ')}.
          </p>
          <p>Normal results for these measurements do not rule out every health condition.</p>
        </div>
      )}

      <div className="patient-summary-section">
        <h4>What should I do next?</h4>
        <ul>
          {summary.nextSteps.map((step, index) => <li key={index}>{step}</li>)}
        </ul>
      </div>

      <button type="button" className="patient-chat-cta" onClick={onOpenChat}>
        <span className="patient-chat-icon"><MessageCircle size={20} /></span>
        <span>
          <strong>Have questions about your report?</strong>
          <small>Ask Nirnay in simple words</small>
        </span>
      </button>

      <details className="patient-details" open={showDetails} onToggle={event => setShowDetails(event.currentTarget.open)}>
        <summary>
          <span>View my detailed results</span>
          {showDetails ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </summary>
        {summary.details.length > 0 ? (
          <div className="patient-details-table">
            {summary.details.map((detail, index) => (
              <div className="patient-detail-row" key={`${detail.testName}-${index}`}>
                <strong>{detail.testName}</strong>
                <span>{detail.value}</span>
                <span>{detail.referenceRange}</span>
                <span className={`status-chip ${detail.status === 'high' || detail.status === 'low' ? 'warn-chip' : detail.status === 'normal' ? 'ready' : 'upcoming'}`}>
                  {detail.status}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p>No detailed confirmed values are available.</p>
        )}
      </details>

      <p className="patient-summary-safety">
        <ShieldAlert size={14} />
        This is educational information, not a diagnosis or treatment plan.
      </p>
    </section>
  );
}
