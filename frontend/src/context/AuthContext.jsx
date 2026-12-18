import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { fetchCurrentUser, loginAccount, registerAccount } from '../api/authApi';
import { setUnauthorizedHandler } from '../api/datasetsApi';
import { clearStoredToken, getStoredToken, isPrivilegedUser, setStoredToken } from '../utils/authStorage';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => getStoredToken());
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(() => Boolean(getStoredToken()));
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalMode, setAuthModalMode] = useState('login');
  const [authNotice, setAuthNotice] = useState('');

  const clearSession = useCallback(() => {
    clearStoredToken();
    setToken('');
    setUser(null);
  }, []);

  const openAuthModal = useCallback((mode = 'login', notice = '') => {
    setAuthModalMode(mode);
    setAuthNotice(notice);
    setAuthModalOpen(true);
  }, []);

  const closeAuthModal = useCallback(() => {
    setAuthModalOpen(false);
    setAuthNotice('');
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      clearSession();
      openAuthModal('login', 'Your session has expired. Please sign in again.');
    });
    return () => setUnauthorizedHandler(null);
  }, [clearSession, openAuthModal]);

  useEffect(() => {
    let cancelled = false;
    const saved = getStoredToken();
    if (!saved) {
      setLoading(false);
      return undefined;
    }

    setLoading(true);
    fetchCurrentUser()
      .then(data => {
        if (!cancelled && data?.user) {
          setUser(data.user);
          setToken(saved);
        }
      })
      .catch(() => {
        if (!cancelled) clearSession();
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [clearSession]);

  const login = useCallback(async ({ email, password }) => {
    const res = await loginAccount({ email, password });
    setStoredToken(res.access_token);
    setToken(res.access_token);
    setUser(res.user);
    setAuthModalOpen(false);
    setAuthNotice('');
    return res.user;
  }, []);

  const register = useCallback(async ({ name, email, password }) => {
    const res = await registerAccount({ name, email, password });
    setStoredToken(res.access_token);
    setToken(res.access_token);
    setUser(res.user);
    setAuthModalOpen(false);
    setAuthNotice('');
    return res.user;
  }, []);

  const logout = useCallback(() => {
    clearSession();
  }, [clearSession]);

  const value = useMemo(
    () => ({
      token,
      user,
      loading,
      isAuthenticated: Boolean(user && token),
      isPrivileged: isPrivilegedUser(user),
      authModalOpen,
      authModalMode,
      authNotice,
      openAuthModal,
      closeAuthModal,
      setAuthModalMode,
      login,
      register,
      logout
    }),
    [
      token,
      user,
      loading,
      authModalOpen,
      authModalMode,
      authNotice,
      openAuthModal,
      closeAuthModal,
      login,
      register,
      logout
    ]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside <AuthProvider>');
  return ctx;
}
