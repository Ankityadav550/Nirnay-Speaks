import React, { useEffect, useRef, useState } from 'react';
import { MessageCircle, Send, RotateCcw, ExternalLink } from 'lucide-react';
import { chatWithReport } from '../api/reportsApi';
import { buildPatientSummary } from '../utils/patientSummary';

export default function AskNirnayChat({ report, dateFormat = 'locale_short', onViewDetailed }) {
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const bottomRef = useRef(null);

  useEffect(() => {
    if (!report?.confirmedByUser) {
      setMessages([]);
      setDraft('');
      setError('');
      return;
    }
    const summary = buildPatientSummary(report);
    const firstMessage = [
      "Hi! I've reviewed your confirmed laboratory report.",
      summary.attention.length
        ? `${summary.attention.map(item => `${item.plainName} is ${item.status} at ${item.value}`).join('; ')}. These findings should be discussed in context, as a laboratory result alone cannot establish a diagnosis.`
        : summary.reassuring.length
          ? "Several measurements are within the reference ranges supplied by this laboratory. That is reassuring for those measurements, but normal results do not rule out every health condition."
          : "I don't have enough confirmed values with reference ranges to summarize whether any result needs attention.",
      "You can ask me to explain a result, tell me what needs attention, or help you prepare questions for your healthcare professional."
    ].join('\n\n');
    setMessages([{ role: 'assistant', content: firstMessage, sources: [] }]);
    setDraft('');
    setError('');
  }, [report?.reportId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending]);

  if (!report?.confirmedByUser) return null;

  const highFindings = (report.structuredValues || []).filter(row =>
    row.reportedFlag || (row.referenceLow != null && row.value != null && row.value < row.referenceLow) ||
    (row.referenceHigh != null && row.value != null && row.value > row.referenceHigh)
  );
  const suggested = highFindings.length
    ? [`What needs attention in ${highFindings[0].testName}?`, 'Explain my report simply', 'What should I ask my doctor?']
    : ['Explain my report simply', 'What looks reassuring?', 'What should I ask my doctor?'];

  async function sendMessage(text) {
    const question = String(text || '').trim();
    if (!question || sending) return;
    setSending(true);
    setError('');
    setDraft('');
    setMessages(prev => [...prev, { role: 'user', content: question }]);

    const context = [
      ...messages.map(m => ({ role: m.role, content: m.content })),
      { role: 'user', content: question }
    ];

    try {
      const result = await chatWithReport(report.reportId, question, context);
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: result.answer, sources: result.sources || [] }
      ]);
    } catch (err) {
      setError(err.message || 'The chat service is unavailable. Please try again.');
      setMessages(prev => prev.slice(0, -1));
      setDraft(question);
    } finally {
      setSending(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    sendMessage(draft);
  }

  return (
    <section className="ask-nirnay-card">
      <div className="ask-nirnay-header">
        <div className="ask-nirnay-icon"><MessageCircle size={20} /></div>
        <div>
          <div className="page-eyebrow">REPORT-AWARE CHAT</div>
          <h3>Have questions about your report?</h3>
          <p>Ask Nirnay about <strong>{report.originalFilename}</strong>. Answers use this report's confirmed values.</p>
        </div>
        {messages.length > 0 && (
          <button
            type="button"
            className="btn-ghost"
            style={{ marginLeft: 'auto' }}
            onClick={() => {
              setMessages([{
                role: 'assistant',
                content: "Hi! I've reviewed your confirmed laboratory report. You can ask me to explain any result or prepare questions for your healthcare professional.",
                sources: []
              }]);
              setDraft('');
              setError('');
            }}
          >
            Clear chat
          </button>
        )}
      </div>

      {messages.length <= 1 && (
        <div className="ask-nirnay-welcome">
          <div className="ask-nirnay-chips">
            {suggested.map(prompt => (
              <button type="button" key={prompt} onClick={() => sendMessage(prompt)} disabled={sending}>
                {prompt}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="ask-nirnay-messages" aria-live="polite">
        {messages.map((message, index) => (
          <div key={index} className={`ask-nirnay-message ${message.role}`}>
            <div className="ask-nirnay-bubble">
              <p>{message.content}</p>
              {message.sources?.length > 0 && (
                <details>
                  <summary>Where did this information come from?</summary>
                  {message.sources.map(source => (
                    <a
                      key={source.chunk_id || source.source_url}
                      href={source.source_url}
                      target="_blank"
                      rel="noreferrer"
                    >
                      {source.source_title || source.source_id || 'Medical reference'} <ExternalLink size={11} />
                    </a>
                  ))}
                </details>
              )}
            </div>
          </div>
        ))}
        {sending && (
          <div className="ask-nirnay-message assistant">
            <div className="ask-nirnay-bubble ask-nirnay-loading">Answering from this report…</div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {error && (
        <div className="ask-nirnay-error" role="alert">
          <span>{error}</span>
          {draft && (
            <button type="button" onClick={() => sendMessage(draft)} disabled={sending}>
              <RotateCcw size={13} /> Retry
            </button>
          )}
        </div>
      )}

      <form className="ask-nirnay-input" onSubmit={handleSubmit}>
        <textarea
          value={draft}
          onChange={event => setDraft(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault();
              sendMessage(draft);
            }
          }}
          placeholder="Ask anything about your report..."
          maxLength={1000}
          rows={2}
          disabled={sending}
        />
        <button type="submit" className="btn-primary" disabled={!draft.trim() || sending}>
          <Send size={15} /> Send
        </button>
      </form>
      {onViewDetailed && (
        <button type="button" className="view-detailed-report-btn" onClick={onViewDetailed}>
          View detailed report
        </button>
      )}
    </section>
  );
}
