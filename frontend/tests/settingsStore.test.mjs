import test from 'node:test';
import assert from 'node:assert/strict';

const store = new Map();
globalThis.localStorage = {
  getItem: key => (store.has(key) ? store.get(key) : null),
  setItem: (key, val) => store.set(key, String(val)),
  removeItem: key => store.delete(key)
};

const {
  DEFAULT_SETTINGS,
  loadSettings,
  saveSettings,
  resetSettings,
  formatAppDate,
  formatFileSize,
  getResolvedTheme,
  getNextTheme
} = await import('../src/utils/settingsStore.js');

test('Settings store persists, validates, and resets defaults', () => {
  localStorage.removeItem('nirnay_speak_settings_v1');
  const initial = loadSettings();
  assert.deepEqual(initial, DEFAULT_SETTINGS);

  const updated = saveSettings({
    theme: 'dark',
    density: 'compact',
    dateFormat: 'iso',
    showPrototypeBadges: false
  });
  assert.equal(updated.theme, 'dark');
  assert.equal(updated.density, 'compact');

  const reloaded = loadSettings();
  assert.equal(reloaded.theme, 'dark');
  assert.equal(reloaded.dateFormat, 'iso');
  assert.equal(reloaded.showPrototypeBadges, false);

  const afterReset = resetSettings();
  assert.deepEqual(afterReset, DEFAULT_SETTINGS);
});

test('Date and file size formatters produce expected output', () => {
  assert.equal(formatAppDate('2026-11-29T12:00:00Z', 'iso'), '2026-11-29 12:00 UTC');
  assert.equal(formatFileSize(512), '512 B');
  assert.equal(formatFileSize(2048), '2.0 KB');
  assert.equal(formatFileSize(2 * 1024 * 1024), '2.00 MB');
});

test('Theme resolver and cycler handle light, dark, and system modes', () => {
  assert.equal(getResolvedTheme('light', true), 'light');
  assert.equal(getResolvedTheme('dark', false), 'dark');
  assert.equal(getResolvedTheme('system', true), 'dark');
  assert.equal(getResolvedTheme('system', false), 'light');
  assert.equal(getNextTheme('light'), 'dark');
  assert.equal(getNextTheme('dark'), 'system');
  assert.equal(getNextTheme('system'), 'light');
});
