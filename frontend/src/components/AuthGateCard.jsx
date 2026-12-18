import React from 'react';
import { Lock, LogIn, UserPlus, ShieldAlert } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export default function AuthGateCard({
  title = 'Sign in required',
  description = 'Please sign in or create an account to access this feature.',
  requirePrivileged = false
}) {
  const { isAuthenticated, user, openAuthModal } = useAuth();

  if (requirePrivileged && isAuthenticated) {
    return (
      <div className="auth-gate-card">
        <span className="auth-gate-icon warning"><ShieldAlert size={24} /></span>
        <h2>Researcher or Admin access required</h2>
        <p>
          You are signed in as <strong>{user?.name}</strong> (<code>{user?.role}</code>). {description}
        </p>
      </div>
    );
  }

  return (
    <div className="auth-gate-card">
      <span className="auth-gate-icon"><Lock size={24} /></span>
      <h2>{title}</h2>
      <p>{description}</p>
      <div className="auth-gate-actions">
        <button type="button" className="btn-primary" onClick={() => openAuthModal('login')}>
          <LogIn size={15} /> Sign In
        </button>
        <button type="button" className="btn-secondary" onClick={() => openAuthModal('register')}>
          <UserPlus size={15} /> Create Account
        </button>
      </div>
    </div>
  );
}
