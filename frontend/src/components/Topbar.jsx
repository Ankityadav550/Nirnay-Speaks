import React from 'react';
import { ChevronRight, RefreshCw, LogIn, LogOut, User, Sun, Moon, Monitor } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { formatRoleLabel } from '../utils/authStorage';

const THEME_BUTTONS = [
  { id: 'light', label: 'Light', icon: Sun },
  { id: 'dark', label: 'Dark', icon: Moon },
  { id: 'system', label: 'System', icon: Monitor }
];

export default function Topbar({
  activeLabel,
  subLabel,
  isResearchMode,
  showPrototypeBadge = true,
  apiStatus,
  onRefresh,
  refreshing,
  theme = 'light',
  onChangeTheme
}) {
  const { isAuthenticated, user, openAuthModal, logout } = useAuth();

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="breadcrumb">
          <span>Nirnay Speak</span>
          <ChevronRight size={14} />
          <strong>{activeLabel}</strong>
          {subLabel && (
            <>
              <ChevronRight size={14} />
              <span className="breadcrumb-dataset">{subLabel}</span>
            </>
          )}
        </div>
      </div>

      <div className="topbar-right">
        {isResearchMode && (
          <span className="milestone-pill research">Research Lab</span>
        )}

        {onChangeTheme && (
          <div className="topbar-theme-toggle" role="group" aria-label="Theme mode">
            {THEME_BUTTONS.map(({ id, label, icon: Icon }) => {
              const active = theme === id;
              return (
                <button
                  key={id}
                  type="button"
                  className={`theme-toggle-btn ${active ? 'active' : ''}`}
                  onClick={() => onChangeTheme(id)}
                  aria-pressed={active}
                  title={`Switch to ${label} theme`}
                  aria-label={`${label} theme`}
                >
                  <Icon size={14} />
                </button>
              );
            })}
          </div>
        )}

        {onRefresh && (
          <button
            type="button"
            className="btn-ghost"
            onClick={onRefresh}
            disabled={refreshing}
            title="Refresh data"
          >
            <RefreshCw size={14} className={refreshing ? 'spin' : ''} />
            <span>Refresh</span>
          </button>
        )}

        {isAuthenticated && user ? (
          <div className="topbar-auth-group">
            <div className="topbar-user-badge" title={user.email}>
              <User size={14} />
              <span className="topbar-user-name">{user.name}</span>
              <span className={`role-badge role-${user.role}`}>{formatRoleLabel(user.role)}</span>
            </div>
            <button type="button" className="btn-ghost topbar-logout-btn" onClick={logout} title="Sign out">
              <LogOut size={14} />
              <span>Logout</span>
            </button>
          </div>
        ) : (
          <button type="button" className="btn-primary topbar-signin-btn" onClick={() => openAuthModal('login')}>
            <LogIn size={14} />
            <span>Sign In</span>
          </button>
        )}
      </div>
    </header>
  );
}
