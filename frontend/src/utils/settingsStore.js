export const SETTINGS_STORAGE_KEY = 'nirnay_speak_settings_v1';

export const DEFAULT_SETTINGS = {
  theme: 'light', // 'light' | 'dark' | 'system'
  density: 'comfortable', // 'comfortable' | 'compact'
  dateFormat: 'locale_short', // 'iso' | 'locale_short' | 'locale_long'
  showPrototypeBadges: true
};

export function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw);
    return {
      theme: ['light', 'dark', 'system'].includes(parsed.theme) ? parsed.theme : DEFAULT_SETTINGS.theme,
      density: ['comfortable', 'compact'].includes(parsed.density) ? parsed.density : DEFAULT_SETTINGS.density,
      dateFormat: ['iso', 'locale_short', 'locale_long'].includes(parsed.dateFormat)
        ? parsed.dateFormat
        : DEFAULT_SETTINGS.dateFormat,
      showPrototypeBadges: typeof parsed.showPrototypeBadges === 'boolean'
        ? parsed.showPrototypeBadges
        : DEFAULT_SETTINGS.showPrototypeBadges
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings) {
  const clean = {
    theme: ['light', 'dark', 'system'].includes(settings.theme) ? settings.theme : DEFAULT_SETTINGS.theme,
    density: ['comfortable', 'compact'].includes(settings.density) ? settings.density : DEFAULT_SETTINGS.density,
    dateFormat: ['iso', 'locale_short', 'locale_long'].includes(settings.dateFormat)
      ? settings.dateFormat
      : DEFAULT_SETTINGS.dateFormat,
    showPrototypeBadges: Boolean(settings.showPrototypeBadges)
  };
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(clean));
  applyUiPreferences(clean);
  return clean;
}

export function resetSettings() {
  localStorage.removeItem(SETTINGS_STORAGE_KEY);
  const defaults = { ...DEFAULT_SETTINGS };
  applyUiPreferences(defaults);
  return defaults;
}

export const THEME_OPTIONS = ['light', 'dark', 'system'];

export function getResolvedTheme(theme = 'light', prefersDark = false) {
  if (theme === 'system') return prefersDark ? 'dark' : 'light';
  return theme === 'dark' ? 'dark' : 'light';
}

export function getNextTheme(theme = 'light') {
  const idx = THEME_OPTIONS.indexOf(theme);
  if (idx === -1) return 'dark';
  return THEME_OPTIONS[(idx + 1) % THEME_OPTIONS.length];
}

export function applyUiPreferences(settings) {
  if (typeof document === 'undefined') return;
  const prefersDark = Boolean(
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-color-scheme: dark)')?.matches
  );
  const resolvedTheme = getResolvedTheme(settings.theme, prefersDark);
  document.documentElement.setAttribute('data-theme', resolvedTheme);
  document.documentElement.setAttribute('data-theme-mode', settings.theme || 'light');
  document.documentElement.setAttribute('data-density', settings.density || 'comfortable');
  document.documentElement.style.colorScheme = resolvedTheme;
}

export function formatAppDate(isoString, dateFormat = 'locale_short') {
  if (!isoString) return '—';
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return '—';

  if (dateFormat === 'iso') {
    return date.toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
  }
  if (dateFormat === 'locale_long') {
    return date.toLocaleString(undefined, {
      year: 'numeric',
      month: 'long',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  }
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit'
  });
}

export function formatFileSize(bytes) {
  if (bytes === null || bytes === undefined) return '—';
  const num = Number(bytes);
  if (!Number.isFinite(num)) return '—';
  if (num < 1024) return `${num} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}
