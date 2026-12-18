import React from 'react';
import {
  Home,
  FileUp,
  FolderClock,
  BookOpenCheck,
  Settings,
  FlaskConical,
  ShieldCheck,
  HeartPulse
} from 'lucide-react';

export const USER_NAV_ITEMS = [
  { id: 'home', label: 'Home', icon: Home },
  { id: 'analyze-report', label: 'Analyze Lab Report', icon: FileUp },
  { id: 'my-reports', label: 'My Reports', icon: FolderClock },
  { id: 'ask-nirnay', label: 'Ask Nirnay', icon: HeartPulse },
  { id: 'settings', label: 'Settings', icon: Settings }
];

export const RESEARCH_NAV_ITEM = {
  id: 'research-lab',
  label: 'Research Lab',
  icon: FlaskConical
};

export default function Sidebar({ activeNav, onSelectNav }) {
  const ResearchIcon = RESEARCH_NAV_ITEM.icon;
  const isResearchActive = activeNav === RESEARCH_NAV_ITEM.id;

  return (
    <aside className="sidebar" aria-label="Primary Navigation">
      <div className="brand">
        <div className="brand-icon">
          <HeartPulse size={20} />
        </div>
        <div>
          <div className="brand-title">Nirnay Speak</div>
          <div className="brand-sub">Lab Report Companion</div>
        </div>
      </div>

      <div className="nav-section-label">Workspace</div>
      <nav className="nav-list" aria-label="User Navigation">
        {USER_NAV_ITEMS.map(item => {
          const Icon = item.icon;
          const isActive = activeNav === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${isActive ? 'active' : ''}`}
              onClick={() => onSelectNav(item.id)}
            >
              <span className="nav-item-left">
                <Icon size={17} />
                <span>{item.label}</span>
              </span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-bottom-group">
        <div className="sidebar-divider" />
        <div className="nav-section-label" style={{ marginTop: 12 }}>Internal Workspace</div>
        <button
          type="button"
          className={`nav-item nav-research-btn ${isResearchActive ? 'active' : ''}`}
          onClick={() => onSelectNav(RESEARCH_NAV_ITEM.id)}
        >
          <span className="nav-item-left">
            <ResearchIcon size={17} />
            <span>{RESEARCH_NAV_ITEM.label}</span>
          </span>
          <span className="nav-stage-tag">ML &amp; Data</span>
        </button>

        <div className="sidebar-footer-card">
          <ShieldCheck size={17} />
          <p>
            Academic research prototype. Does not diagnose conditions or replace qualified clinical care.
          </p>
        </div>
      </div>
    </aside>
  );
}
