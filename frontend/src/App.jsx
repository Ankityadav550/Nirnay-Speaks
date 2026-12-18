import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { CircleAlert } from 'lucide-react';
import Sidebar, { RESEARCH_NAV_ITEM, USER_NAV_ITEMS } from './components/Sidebar';
import Topbar from './components/Topbar';
import HomePage from './components/HomePage';
import AnalyzeReportPage from './components/AnalyzeReportPage';
import MyReportsPage from './components/MyReportsPage';
import KnowledgeSourcesPage from './components/KnowledgeSourcesPage';
import SettingsPage from './components/SettingsPage';
import ResearchLabPage from './components/ResearchLabPage';
import AskNirnayPage from './components/AskNirnayPage';
import GlobalNirnayChat from './components/GlobalNirnayChat';
import AuthModal from './components/AuthModal';
import AuthGateCard from './components/AuthGateCard';
import { useAuth } from './context/AuthContext';
import { fetchHealth } from './api/datasetsApi';
import {
  applyUiPreferences,
  loadSettings,
  resetSettings,
  saveSettings
} from './utils/settingsStore';

export default function App() {
  const { isAuthenticated, isPrivileged, openAuthModal } = useAuth();
  const [activeNav, setActiveNav] = useState('home');
  const [apiStatus, setApiStatus] = useState('checking');
  const [persistenceStatus, setPersistenceStatus] = useState(null);
  const [researchSubLabel, setResearchSubLabel] = useState('Dataset Explorer');
  const [openReportId, setOpenReportId] = useState('');
  const [globalChatOpen, setGlobalChatOpen] = useState(false);
  const [settings, setSettings] = useState(() => {
    const initial = loadSettings();
    applyUiPreferences(initial);
    return initial;
  });

  const checkBackendHealth = useCallback(async () => {
    setApiStatus('checking');
    try {
      const health = await fetchHealth();
      setApiStatus('online');
      setPersistenceStatus(health?.persistence || null);
    } catch {
      setApiStatus('offline');
      setPersistenceStatus(null);
    }
  }, []);

  useEffect(() => {
    checkBackendHealth();
  }, [checkBackendHealth]);

  useEffect(() => {
    if (settings.theme !== 'system' || typeof window === 'undefined' || !window.matchMedia) {
      return undefined;
    }
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applyUiPreferences(settings);
    if (typeof media.addEventListener === 'function') {
      media.addEventListener('change', onChange);
      return () => media.removeEventListener('change', onChange);
    }
    if (typeof media.addListener === 'function') {
      media.addListener(onChange);
      return () => media.removeListener(onChange);
    }
    return undefined;
  }, [settings]);

  const handleChangeTheme = useCallback(nextTheme => {
    setSettings(prev => saveSettings({ ...prev, theme: nextTheme }));
  }, []);

  function handleSaveSettings(nextSettings) {
    const saved = saveSettings(nextSettings);
    setSettings(saved);
    return saved;
  }

  function handleResetSettings() {
    const defaults = resetSettings();
    setSettings(defaults);
    return defaults;
  }

  function handleOpenReportDetails(reportId) {
    setOpenReportId(reportId);
    setActiveNav('ask-nirnay');
  }

  const activeNavLabel = useMemo(() => {
    if (activeNav === RESEARCH_NAV_ITEM.id) {
      return RESEARCH_NAV_ITEM.label;
    }
    return USER_NAV_ITEMS.find(item => item.id === activeNav)?.label || 'Home';
  }, [activeNav]);

  const isResearchMode = activeNav === RESEARCH_NAV_ITEM.id;

  return (
    <div className="app-shell">
      <Sidebar activeNav={activeNav} onSelectNav={setActiveNav} />

      <div className="workspace-wrap">
        <Topbar
          activeLabel={activeNavLabel}
          subLabel={isResearchMode ? researchSubLabel : ''}
          isResearchMode={isResearchMode}
          showPrototypeBadge={settings.showPrototypeBadges}
          apiStatus={apiStatus}
          onRefresh={checkBackendHealth}
          refreshing={apiStatus === 'checking'}
          theme={settings.theme}
          onChangeTheme={handleChangeTheme}
        />

        <main className="main-content">
          {activeNav === 'home' && (
            <HomePage
              onNavigate={setActiveNav}
              onOpenReportDetails={handleOpenReportDetails}
              persistenceStatus={persistenceStatus}
              dateFormat={settings.dateFormat}
              onOpenGlobalChat={() => {
                if (!isAuthenticated) {
                  openAuthModal('login', 'Sign in to chat with Nirnay.');
                } else {
                  setGlobalChatOpen(true);
                }
              }}
            />
          )}
          {activeNav === 'analyze-report' && (
            isAuthenticated ? (
              <AnalyzeReportPage
                onOpenReportDetails={handleOpenReportDetails}
                onNavigateMyReports={() => setActiveNav('my-reports')}
                persistenceStatus={persistenceStatus}
              />
            ) : (
              <AuthGateCard
                title="Sign in to analyze a lab report"
                description="Your uploaded reports and extracted values are stored privately under your account."
              />
            )
          )}
          {activeNav === 'my-reports' && (
            isAuthenticated ? (
              <MyReportsPage
                onNavigate={setActiveNav}
                initialReportId={openReportId}
                onClearInitialReportId={() => setOpenReportId('')}
                dateFormat={settings.dateFormat}
                persistenceStatus={persistenceStatus}
              />
            ) : (
              <AuthGateCard
                title="Sign in to view your reports"
                description="Sign in to access your saved laboratory reports, edits, and interpretations."
              />
            )
          )}
          {activeNav === 'ask-nirnay' && (
            isAuthenticated ? (
              <AskNirnayPage
                initialReportId={openReportId}
                onClearInitialReportId={() => setOpenReportId('')}
              />
            ) : (
              <AuthGateCard
                title="Sign in to ask Nirnay"
                description="Report-aware chat is protected so only you can discuss your confirmed lab results."
              />
            )
          )}
          {activeNav === 'knowledge-sources' && (
            isAuthenticated ? (
              <KnowledgeSourcesPage
                dateFormat={settings.dateFormat}
                persistenceStatus={persistenceStatus}
                canManageSources={isPrivileged}
              />
            ) : (
              <AuthGateCard
                title="Sign in to browse the Knowledge Base"
                description="Viewing curated RAG sources requires an account; uploading or rebuilding sources requires Researcher or Admin role."
              />
            )
          )}
          {activeNav === 'settings' && (
            <SettingsPage
              settings={settings}
              onSaveSettings={handleSaveSettings}
              onResetSettings={handleResetSettings}
              onChangeTheme={handleChangeTheme}
              onNavigate={setActiveNav}
              persistenceStatus={persistenceStatus}
            />
          )}
          {activeNav === 'research-lab' && (
            <ResearchLabPage
              onBackToHome={() => setActiveNav('home')}
              onContextChange={setResearchSubLabel}
            />
          )}

          <footer className="app-footer">
            <CircleAlert size={14} />
            <span>
              Nirnay Speak is an academic AI research prototype. Outputs are for educational and research purposes only and must not be used for medical diagnosis or patient care.
            </span>
          </footer>
        </main>
      </div>
      <GlobalNirnayChat
        hidden={activeNav === 'ask-nirnay' || !isAuthenticated}
        open={globalChatOpen && isAuthenticated}
        onOpenChange={setGlobalChatOpen}
      />
      <AuthModal />
    </div>
  );
}
