import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildAuthHeaders,
  formatRoleLabel,
  hasRole,
  isPrivilegedUser,
  validateRegistrationInput
} from '../src/utils/authStorage.js';

test('buildAuthHeaders attaches Bearer token only when present', () => {
  assert.deepEqual(buildAuthHeaders({ 'Content-Type': 'application/json' }, ''), {
    'Content-Type': 'application/json'
  });
  assert.deepEqual(buildAuthHeaders({ 'Content-Type': 'application/json' }, 'tok123'), {
    'Content-Type': 'application/json',
    Authorization: 'Bearer tok123'
  });
});

test('hasRole and isPrivilegedUser enforce RBAC roles accurately', () => {
  const regular = { role: 'user' };
  const researcher = { role: 'researcher' };
  const admin = { role: 'admin' };

  assert.equal(hasRole(regular, 'user'), true);
  assert.equal(hasRole(regular, 'researcher', 'admin'), false);
  assert.equal(isPrivilegedUser(null), false);
  assert.equal(isPrivilegedUser(regular), false);
  assert.equal(isPrivilegedUser(researcher), true);
  assert.equal(isPrivilegedUser(admin), true);
  assert.equal(formatRoleLabel('admin'), 'Admin');
  assert.equal(formatRoleLabel('researcher'), 'Researcher');
  assert.equal(formatRoleLabel('user'), 'User');
});

test('validateRegistrationInput checks name, email, and min 8-char password', () => {
  assert.match(validateRegistrationInput({ name: 'A', email: 'a@b.com', password: 'Password1!' }), /Name/);
  assert.match(validateRegistrationInput({ name: 'Asha', email: 'invalid', password: 'Password1!' }), /email/);
  assert.match(validateRegistrationInput({ name: 'Asha', email: 'asha@example.com', password: 'short' }), /8 characters/);
  assert.equal(validateRegistrationInput({ name: 'Asha', email: 'asha@example.com', password: 'Password1!' }), '');
});
