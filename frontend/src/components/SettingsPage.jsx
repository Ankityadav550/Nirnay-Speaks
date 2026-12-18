import React, { useEffect, useState } from 'react';
import { CheckCircle2, RotateCcw, Save, Sun, Moon, Monitor } from 'lucide-react';

export default function SettingsPage({ settings, onSaveSettings, onResetSettings, onChangeTheme, persistenceStatus }) {
  const [draft, setDraft] = useState(settings);
  const [feedback, setFeedback] = useState('');

  useEffect(() => setDraft(settings), [settings]);

  function save(event) {
    event?.preventDefault?.();
    onSaveSettings(draft);
    setFeedback('Settings saved.');
  }

  function reset() {
    const defaults = onResetSettings();
    setDraft(defaults);
    setFeedback('Settings reset.');
  }

  return (
    <div className="user-page-wrap">
      <div className="page-header ml-header-row">
        <div><div className="page-eyebrow">PREFERENCES</div><h1>Settings</h1><p>Adjust how Nirnay Speak appears on this device.</p></div>
        <div className="ml-actions">
          <button type="button" className="btn-secondary" onClick={reset}><RotateCcw size={14} /> Reset</button>
          <button type="button" className="btn-primary" onClick={save}><Save size={14} /> Save</button>
        </div>
      </div>
      {feedback && <div className="info-banner" role="status"><CheckCircle2 size={17} /> {feedback}</div>}

      <form className="settings-grid" onSubmit={save}>
        <section className="panel-card">
          <div className="panel-head"><div><h3>Appearance</h3><p>Choose how the application looks</p></div></div>
          <div className="theme-choice-grid">
            {[['light', 'Light', Sun], ['dark', 'Dark', Moon], ['system', 'System', Monitor]].map(([id, label, Icon]) => (
              <button
                type="button"
                key={id}
                aria-pressed={draft.theme === id}
                className={`choice-tile ${draft.theme === id ? 'active' : ''}`}
                onClick={() => {
                  setDraft(prev => ({ ...prev, theme: id }));
                  if (onChangeTheme) {
                    onChangeTheme(id);
                    setFeedback(`${label} theme applied.`);
                  } else {
                    setFeedback('');
                  }
                }}
              >
                <Icon size={18} /><span>{label}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="panel-card">
          <div className="panel-head"><div><h3>Display</h3><p>Choose layout and date preferences</p></div></div>
          <div className="settings-fields">
            <label className="form-field"><span>Layout</span>
              <select value={draft.density} onChange={e => setDraft(prev => ({ ...prev, density: e.target.value }))}>
                <option value="comfortable">Comfortable</option><option value="compact">Compact</option>
              </select>
            </label>
            <label className="form-field"><span>Date format</span>
              <select value={draft.dateFormat} onChange={e => setDraft(prev => ({ ...prev, dateFormat: e.target.value }))}>
                <option value="locale_short">Short date</option>
                <option value="locale_long">Long date</option>
                <option value="iso">ISO date</option>
              </select>
            </label>
          </div>
        </section>

        <section className="panel-card">
          <div className="panel-head"><div><h3>Privacy & storage</h3></div></div>
          <ul className="settings-info-list">
            <li>Uploaded reports are saved in the server's private upload directory and report metadata is stored in MongoDB.</li>
            <li>Database status: <strong>{persistenceStatus?.connected ? 'Connected' : 'Unavailable'}</strong>.</li>
            <li>Files are not automatically deleted. Use Delete Report in My Reports to remove a report and its stored file.</li>
            <li>Chat messages are kept only in the active page session. Reports, interpretations, and accounts are protected by JWT authentication and role-based access control.</li>
          </ul>
        </section>
      </form>
    </div>
  );
}
