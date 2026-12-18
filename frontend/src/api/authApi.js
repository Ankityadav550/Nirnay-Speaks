import { requestJson } from './datasetsApi';

export function registerAccount({ name, email, password }) {
  return requestJson('/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, email, password }),
    skipAuth: true,
    skipUnauthorizedHandler: true
  });
}

export function loginAccount({ email, password }) {
  return requestJson('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
    skipAuth: true,
    skipUnauthorizedHandler: true
  });
}

export function fetchCurrentUser() {
  return requestJson('/auth/me', { skipUnauthorizedHandler: true });
}
