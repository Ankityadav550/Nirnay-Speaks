import React, { useEffect, useRef, useState } from 'react';
import { Bot, X, Plus, Send, MessageCircle, ChevronDown, ExternalLink, RotateCcw } from 'lucide-react';
import { fetchReports, chatWithNirnay, chatWithReport } from '../api/reportsApi';

const WELCOME = "Hi! I'm Nirnay.\n\nYou can ask me questions, learn about health and laboratory tests, or simply explore something you're curious about.\n\nIf you have a laboratory report, you can also connect it to our conversation and I'll help explain your results in simple words.";
const STARTERS = [
  'Explain a blood test in simple terms',
  'What is a CBC?',
  'How does HbA1c work?',
  'Help me understand a medical term'
];

export default function GlobalNirnayChat({ hidden = false, open: controlledOpen, onOpenChange }) {
  const [internalOpen, setInternalOpen] = useState(false);
  const open = controlledOpen ?? internalOpen;
  const setOpen = value => {
    setInternalOpen(value);
    onOpenChange?.(value);
  };
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [reports, setReports] = useState([]);
  const [reportsLoaded, setReportsLoaded] = useState(false);
  const [reportId, setReportId] = useState('');
  const [loadingReports, setLoadingReports] = useState(false);
  const bottomRef = useRef(null);
  const inputRef = useRef(null);
  const sessionEpoch = useRef(0);

  useEffect(() => {
    if (!open || reportsLoaded || loadingReports) return;
    setLoadingReports(true);
    fetchReports({ status: 'confirmed', sort: 'newest', page: 1, limit: 50 })
      .then(data => setReports(data.reports || []))
      .catch(() => setReports([]))
      .finally(() => {
        setReportsLoaded(true);
        setLoadingReports(false);
      });
  }, [open, reportsLoaded, loadingReports]);

  useEffect(() => {
    if (hidden && open) setOpen(false);
  }, [hidden, open]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, sending]);

  useEffect(() => {
    if (!open) return undefined;
    const handleKeyDown = event => {
      if (event.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open]);

  function chooseReport(nextId) {
    if (nextId === reportId) return;
    sessionEpoch.current += 1;
    setSending(false);
    setReportId(nextId);
    setMessages([]);
    setError('');
  }

  function newChat() {
    sessionEpoch.current += 1;
    setSending(false);
    setMessages([]);
    setQuestion('');
    setError('');
    requestAnimationFrame(() => inputRef.current?.focus());
  }

  async function submitMessage(text) {
    const clean = String(text || '').trim();
    if (!clean || sending) return;
    setQuestion('');
    setError('');
    const previous = messages;
    const nextMessages = [...previous, { role: 'user', content: clean }];
    setMessages(nextMessages);
    setSending(true);
    const requestEpoch = ++sessionEpoch.current;
    try {
      const history = previous.slice(-10).map(({ role, content }) => ({ role, content }));
      const result = reportId
        ? await chatWithReport(reportId, clean, [...history, { role: 'user', content: clean }])
        : await chatWithNirnay(clean, [...history, { role: 'user', content: clean }]);
      if (requestEpoch === sessionEpoch.current) {
        setMessages(current => [...current, {
          role: 'assistant',
          content: result.answer,
          sources: Array.isArray(result.sources) ? result.sources : []
        }]);
      }
    } catch (err) {
      if (requestEpoch === sessionEpoch.current) {
        setError(err.message || 'Nirnay is unavailable right now. Please try again.');
        setQuestion(clean);
        setMessages(previous);
      }
    } finally {
      if (requestEpoch === sessionEpoch.current) setSending(false);
    }
  }

  if (hidden) return null;

  return (
    <>
      <button
        type="button"
        className="global-chat-launcher"
        aria-label="Ask Nirnay"
        title="Ask Nirnay"
        onClick={() => setOpen(true)}
      >
        <MessageCircle size={23} />
        <span className="global-chat-launcher-label">Ask Nirnay</span>
      </button>

      {open && (
        <div className="global-chat-layer">
          <button type="button" className="global-chat-scrim" aria-label="Close Ask Nirnay" onClick={() => setOpen(false)} />
          <aside className="global-chat-drawer" role="dialog" aria-modal="true" aria-label="Ask Nirnay assistant">
            <header className="global-chat-header">
              <div className="global-chat-brand">
                <span className="global-chat-brand-icon"><Bot size={19} /></span>
                <div><strong>Ask Nirnay</strong><small>Your AI assistant</small></div>
              </div>
              <div className="global-chat-header-actions">
                <button type="button" aria-label="New chat" title="New chat" onClick={newChat}><Plus size={18} /></button>
                <button type="button" aria-label="Close chat" title="Close" onClick={() => setOpen(false)}><X size={19} /></button>
              </div>
            </header>

            <div className="global-chat-context">
              <label htmlFor="global-chat-report">Report context</label>
              <div className="global-chat-select-wrap">
                <select
                  id="global-chat-report"
                  value={reportId}
                  onChange={event => chooseReport(event.target.value)}
                  disabled={loadingReports}
                  aria-label="Choose an optional report context"
                >
                  <option value="">General conversation</option>
                  {reports.map(report => (
                    <option key={report.reportId} value={report.reportId}>{report.originalFilename}</option>
                  ))}
                </select>
                <ChevronDown size={14} />
              </div>
              <span className={reportId ? 'global-chat-context-pill active' : 'global-chat-context-pill'}>
                {reportId ? `Discussing: ${reports.find(report => report.reportId === reportId)?.originalFilename || 'Selected report'}` : 'No report attached'}
              </span>
            </div>

            <div className="global-chat-messages" aria-live="polite">
              {messages.length === 0 ? (
                <>
                  <div className="global-chat-message assistant">
                    <div className="global-chat-avatar"><Bot size={15} /></div>
                    <div className="global-chat-bubble welcome-bubble">{WELCOME}</div>
                  </div>
                  <div className="global-chat-starters">
                    {STARTERS.map(starter => (
                      <button type="button" key={starter} disabled={sending} onClick={() => submitMessage(starter)}>{starter}</button>
                    ))}
                  </div>
                </>
              ) : messages.map((message, index) => (
                <div className={`global-chat-message ${message.role}`} key={`${index}-${message.role}`}>
                  {message.role === 'assistant' && <div className="global-chat-avatar"><Bot size={15} /></div>}
                  <div className="global-chat-bubble">
                    <p>{message.content}</p>
                    {message.sources?.length > 0 && (
                      <details className="global-chat-sources">
                        <summary>Sources</summary>
                        {message.sources.map(source => (
                          <a key={source.chunk_id} href={source.source_url} target="_blank" rel="noreferrer">
                            {source.source_title || 'Medical reference'} <ExternalLink size={11} />
                          </a>
                        ))}
                      </details>
                    )}
                  </div>
                </div>
              ))}
              {sending && (
                <div className="global-chat-message assistant">
                  <div className="global-chat-avatar"><Bot size={15} /></div>
                  <div className="global-chat-bubble global-chat-typing"><i /><i /><i /></div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>

            {error && (
              <div className="global-chat-error" role="alert">
                <span>{error}</span>
                {question && <button type="button" onClick={() => submitMessage(question)} disabled={sending}><RotateCcw size={13} /> Retry</button>}
              </div>
            )}

            <form className="global-chat-composer" onSubmit={event => { event.preventDefault(); submitMessage(question); }}>
              <textarea
                ref={inputRef}
                value={question}
                onChange={event => setQuestion(event.target.value)}
                onKeyDown={event => {
                  if (event.key === 'Enter' && !event.shiftKey) {
                    event.preventDefault();
                    submitMessage(question);
                  }
                }}
                placeholder="Message Nirnay..."
                maxLength={1000}
                rows={2}
                disabled={sending}
                aria-label="Message Nirnay"
              />
              <button type="submit" className="global-chat-send" disabled={!question.trim() || sending} aria-label="Send message">
                <Send size={16} />
              </button>
            </form>
            <p className="global-chat-safety">For learning and general information only—not a diagnosis.</p>
          </aside>
        </div>
      )}
    </>
  );
}
