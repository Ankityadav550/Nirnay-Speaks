export const AUTH_TOKEN_KEY = 'nirnay_speak_auth_token_v1';

export function getStoredToken() {
  try {
    return typeof localStorage !== 'undefined' ? (localStorage.getItem(AUTH_TOKEN_KEY) || '') : '';
  } catch {
    return '';
  }
}

export function setStoredToken(token) {
  try {
    if (typeof localStorage === 'undefined') return;
    if (token) {
      localStorage.setItem(AUTH_TOKEN_KEY, String(token));
    } else {
      localStorage.removeItem(AUTH_TOKEN_KEY);
    }
  } catch {
    // Ignore storage errors (e.g., private browsing restrictions)
  }
}

export function clearStoredToken() {
  setStoredToken('');
}

export function buildAuthHeaders(existingHeaders = {}, token = getStoredToken()) {
  const headers = { ...(existingHeaders || {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

export function hasRole(user, ...roles) {
  if (!user || !user.role) return false;
  return roles.includes(user.role);
}

export function isPrivilegedUser(user) {
  return hasRole(user, 'researcher', 'admin');
}

export function formatRoleLabel(role) {
  if (role === 'admin') return 'Admin';
  if (role === 'researcher') return 'Researcher';
  return 'User';
}

export function validateRegistrationInput({ name = '', email = '', password = '' } = {}) {
  const cleanName = String(name).trim();
  const cleanEmail = String(email).trim().toLowerCase();
  if (cleanName.length < 2) return 'Name must be at least 2 characters.';
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(cleanEmail)) return 'Please enter a valid email address.';
  if (String(password).length < 8) return 'Password must be at least 8 characters.';
  return '';
}
