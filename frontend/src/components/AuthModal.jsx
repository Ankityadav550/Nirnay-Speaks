import React, { useEffect, useState } from 'react';
import { Lock, LogIn, UserPlus, X, AlertCircle } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { validateRegistrationInput } from '../utils/authStorage';

export default function AuthModal() {
  const {
    authModalOpen,
    authModalMode,
    authNotice,
    closeAuthModal,
    setAuthModalMode,
    login,
    register
  } = useAuth();

  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (authModalOpen) {
      setError('');
    }
  }, [authModalOpen, authModalMode]);

  useEffect(() => {
    if (!authModalOpen) return undefined;
    const onKeyDown = e => {
      if (e.key === 'Escape') closeAuthModal();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [authModalOpen, closeAuthModal]);

  if (!authModalOpen) return null;

  const isRegister = authModalMode === 'register';

  async function handleSubmit(event) {
    event.preventDefault();
    setError('');

    if (isRegister) {
      const validationMsg = validateRegistrationInput({ name, email, password });
      if (validationMsg) {
        setError(validationMsg);
        return;
      }
    } else if (!email.trim() || !password) {
      setError('Please enter your email and password.');
      return;
    }

    setSubmitting(true);
    try {
      if (isRegister) {
        await register({ name: name.trim(), email: email.trim().toLowerCase(), password });
      } else {
        await login({ email: email.trim().toLowerCase(), password });
      }
      setName('');
      setPassword('');
    } catch (err) {
      setError(err.message || (isRegister ? 'Registration failed.' : 'Sign in failed.'));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-modal-backdrop" role="dialog" aria-modal="true" aria-label={isRegister ? 'Create account' : 'Sign in'}>
      <div className="auth-modal-card">
        <div className="auth-modal-header">
          <div className="auth-modal-brand">
            <span className="auth-modal-icon"><Lock size={18} /></span>
            <div>
              <h2>{isRegister ? 'Create your account' : 'Sign in to Nirnay Speak'}</h2>
              <p>{isRegister ? 'Start saving and analyzing your lab reports securely.' : 'Access your saved reports, AI chat, and workspace tools.'}</p>
            </div>
          </div>
          <button type="button" className="btn-ghost" onClick={closeAuthModal} aria-label="Close sign in dialog">
            <X size={18} />
          </button>
        </div>

        <div className="auth-tab-row" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={!isRegister}
            className={`auth-tab ${!isRegister ? 'active' : ''}`}
            onClick={() => setAuthModalMode('login')}
          >
            <LogIn size={14} /> Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={isRegister}
            className={`auth-tab ${isRegister ? 'active' : ''}`}
            onClick={() => setAuthModalMode('register')}
          >
            <UserPlus size={14} /> Register
          </button>
        </div>

        {authNotice && (
          <div className="auth-notice-banner" role="status">
            <AlertCircle size={15} />
            <span>{authNotice}</span>
          </div>
        )}

        {error && (
          <div className="auth-error-banner" role="alert">
            <AlertCircle size={15} />
            <span>{error}</span>
          </div>
        )}

        <form className="auth-form" onSubmit={handleSubmit}>
          {isRegister && (
            <label className="auth-field">
              <span>Full Name</span>
              <input
                type="text"
                value={name}
                onChange={e => setName(e.target.value)}
                placeholder="e.g., Asha Verma"
                autoComplete="name"
                required
              />
            </label>
          )}

          <label className="auth-field">
            <span>Email Address</span>
            <input
              type="email"
              value={email}
              onChange={e => setEmail(e.target.value)}
              placeholder="you@example.com"
              autoComplete="email"
              required
            />
          </label>

          <label className="auth-field">
            <span>Password</span>
            <input
              type="password"
              value={password}
              onChange={e => setPassword(e.target.value)}
              placeholder={isRegister ? 'At least 8 characters' : 'Enter your password'}
              autoComplete={isRegister ? 'new-password' : 'current-password'}
              minLength={isRegister ? 8 : undefined}
              required
            />
          </label>

          <button type="submit" className="btn-primary auth-submit-btn" disabled={submitting}>
            {submitting ? 'Please wait…' : (isRegister ? 'Create Account' : 'Sign In')}
          </button>
        </form>
      </div>
    </div>
  );
}
