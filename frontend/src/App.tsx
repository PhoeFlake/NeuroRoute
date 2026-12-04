import React, { useEffect, useState } from 'react';
import { Settings } from 'lucide-react';
import { api } from './api';
import { BenchmarkArena } from './components/BenchmarkArena';
import { InferenceStudio } from './components/InferenceStudio';
import { KnowledgeBase } from './components/KnowledgeBase';
import { SettingsModal } from './components/SettingsModal';
import { TelemetryOptimizer } from './components/TelemetryOptimizer';
import type { ExecutionMode, HealthResponse, PolicyState, PresetItem } from './types';

type Tab = 'ask' | 'compare' | 'documents' | 'learning';

const NAV_TABS: Array<{ id: Tab; label: string }> = [
  { id: 'ask', label: 'Ask' },
  { id: 'compare', label: 'Compare' },
  { id: 'documents', label: 'Documents' },
  { id: 'learning', label: 'Learning' },
];

export function App() {
  const [activeTab, setActiveTab] = useState<Tab>('ask');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [telemetryRefresh, setTelemetryRefresh] = useState(0);
  const [observedSimFallback, setObservedSimFallback] = useState(false);

  const loadBootstrap = async () => {
    try {
      const [h, p] = await Promise.all([api.getHealth(), api.getPresets()]);
      setHealth(h);
      setPresets(p.presets);
      if (h.execution_mode === 'live_groq') {
        setObservedSimFallback(false);
      }
    } catch {
      // Backend might still be booting
    }
  };

  useEffect(() => {
    loadBootstrap();
  }, []);

  const handlePolicyUpdated = (policy: PolicyState) => {
    setHealth((prev) => (prev ? { ...prev, policy } : prev));
    setTelemetryRefresh((n) => n + 1);
  };

  const handleExecutionObserved = (execMode: ExecutionMode) => {
    setObservedSimFallback(execMode !== 'live_groq');
    setTelemetryRefresh((n) => n + 1);
  };

  const isTruthfullyLive =
    health?.execution_mode === 'live_groq' && !observedSimFallback;

  return (
    <div className="min-h-screen brutal-dot-bg text-[#F4F4F0]">
      <header className="sticky top-0 z-30 border-b-2 border-[#F4F4F0] bg-[#09090B]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-4 px-5 py-4">
          <div className="font-display text-2xl font-black tracking-tight text-[#F4F4F0]">
            NeuroRoute
          </div>

          <nav className="flex items-center gap-2" aria-label="Main navigation">
            {NAV_TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`rounded-[5px] border-[1.5px] px-4 py-2 font-sans text-sm font-semibold transition ${
                    active
                      ? 'border-[#3875F6] bg-[#3875F6] text-white shadow-[3px_3px_0px_#F4F4F0]'
                      : 'border-[#F4F4F0]/60 bg-[#111116] text-[#F4F4F0] hover:border-[#3875F6]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className={`flex items-center gap-2.5 px-3.5 py-2 font-sans text-sm font-semibold ${
              isTruthfullyLive
                ? 'brutal-btn-blue text-[#F4F4F0]'
                : 'brutal-btn-orange text-[#F4F4F0]'
            }`}
          >
            <span
              className={`h-2.5 w-2.5 shrink-0 ${
                isTruthfullyLive ? 'bg-[#3875F6]' : 'bg-[#FF5436]'
              }`}
            />
            <span>
              {isTruthfullyLive ? 'Live (Groq connected)' : 'Demo mode (no key)'}
            </span>
            <Settings className="h-3.5 w-3.5 opacity-80" />
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-5 py-10">
        {activeTab === 'ask' && (
          <InferenceStudio
            presets={presets}
            onPolicyUpdated={handlePolicyUpdated}
            onRunCompleted={handleExecutionObserved}
          />
        )}
        {activeTab === 'compare' && (
          <BenchmarkArena onModeObserved={handleExecutionObserved} />
        )}
        {activeTab === 'documents' && <KnowledgeBase />}
        {activeTab === 'learning' && (
          <TelemetryOptimizer
            refreshSignal={telemetryRefresh}
            onPolicyUpdated={handlePolicyUpdated}
            onNavigateCompare={() => setActiveTab('compare')}
          />
        )}
      </main>

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        health={health}
        isTruthfullyLive={isTruthfullyLive}
        onUpdated={loadBootstrap}
      />
    </div>
  );
}

export default App;
