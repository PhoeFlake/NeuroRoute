import React, { useEffect, useState } from 'react';
import { Settings } from 'lucide-react';
import { api } from './api';
import { BenchmarkArena } from './components/BenchmarkArena';
import { InferenceStudio } from './components/InferenceStudio';
import { KnowledgeBase } from './components/KnowledgeBase';
import { SettingsModal } from './components/SettingsModal';
import { TelemetryOptimizer } from './components/TelemetryOptimizer';
import type { HealthResponse, PolicyState, PresetItem } from './types';

type Tab = 'studio' | 'benchmark' | 'rag' | 'telemetry';

const TAB_META: Record<
  Tab,
  { code: string; label: string; title: string; subtitle: string }
> = {
  studio: {
    code: '01',
    label: '01 INFERENCE STUDIO',
    title: 'NEUROROUTE ENGINE',
    subtitle:
      'Dynamically constructs, executes, verifies, and auto-escalates per-query computational graphs across Groq LPU tiers, Hybrid RAG, and AST tools.',
  },
  benchmark: {
    code: '02',
    label: '02 BENCHMARK ARENA',
    title: 'BENCHMARK ARENA',
    subtitle:
      'Head-to-head evaluation comparing NeuroRoute Adaptive DAGs against Fixed Small (8B) and Fixed Large (120B + RAG + Verifier) baselines.',
  },
  rag: {
    code: '03',
    label: '03 KNOWLEDGE BASE',
    title: 'HYBRID VECTOR RAG',
    subtitle:
      'Local sub-3ms word + subword TF-IDF cosine retrieval store. Probe semantic thresholds live or ingest new TXT/MD/PDF documents.',
  },
  telemetry: {
    code: '04',
    label: '04 SELF-OPTIMIZER',
    title: 'POLICY OPTIMIZER',
    subtitle:
      'Online bandit & threshold self-optimization loop backed by SQLite telemetry. Learns optimal routing cutoffs from escalations and human feedback.',
  },
};

export function App() {
  const [activeTab, setActiveTab] = useState<Tab>('studio');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [telemetryRefresh, setTelemetryRefresh] = useState(0);

  const loadBootstrap = async () => {
    try {
      const [h, p] = await Promise.all([api.getHealth(), api.getPresets()]);
      setHealth(h);
      setPresets(p.presets);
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

  const isLive = health?.execution_mode === 'live_groq';
  const currentMeta = TAB_META[activeTab];

  return (
    <div className="min-h-screen brutal-dot-bg text-[#F4F4F0]">
      {/* Stark SNH'26 Top Header with 2px solid white divider */}
      <header className="sticky top-0 z-30 border-b-2 border-[#F4F4F0] bg-[#09090B]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-5 py-3.5">
          <div className="leading-none">
            <div className="font-display text-2xl font-black tracking-tight text-[#F4F4F0]">
              NEUROROUTE
            </div>
            <div className="mt-1 font-mono text-[10px] tracking-[0.28em] text-[#9A9AA6] uppercase">
              SNH&apos;26 · AI TRACK
            </div>
          </div>

          <div className="hidden md:block font-mono text-[11px] tracking-[0.22em] text-[#A8A8B3] uppercase">
            SELF-OPTIMIZING INFERENCE ARCHITECTURE
          </div>

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className={`flex items-center gap-2 px-3.5 py-1.5 font-mono text-[11px] font-semibold tracking-wider uppercase ${
              isLive
                ? 'brutal-btn-blue text-[#F4F4F0]'
                : 'brutal-btn-orange text-[#F4F4F0]'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-none ${
                isLive ? 'bg-[#3875F6]' : 'bg-[#FF5436]'
              }`}
            />
            <span>{isLive ? 'LIVE GROQ LPU' : 'SIMULATION'}</span>
            <Settings className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {/* Main Content Wrapper */}
      <main className="mx-auto max-w-6xl px-5 py-8">
        {/* SNH'26 Hero Title & Section Jump Pills */}
        <section className="mb-8">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="font-mono text-[11px] tracking-[0.24em] text-[#8E8E9B] uppercase">
              SNH — BUILD. BREAK. INNOVATE.
            </div>
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              className="brutal-btn-blue px-3.5 py-1.5 font-mono text-[11px] font-semibold tracking-[0.16em] text-[#F4F4F0] uppercase"
            >
              GROQ FLEET &amp; API KEY →
            </button>
          </div>

          <h1 className="font-display text-4xl font-black tracking-tight text-[#F4F4F0] sm:text-5xl uppercase">
            {currentMeta.title}
          </h1>
          <p className="mt-2.5 max-w-2xl text-sm leading-relaxed text-[#A1A1AA]">
            {currentMeta.subtitle}
          </p>

          {/* Signature SNH'26 Bordered Section Pills */}
          <nav className="mt-5 flex flex-wrap items-center gap-2.5">
            {(Object.keys(TAB_META) as Tab[]).map((tabId) => {
              const active = activeTab === tabId;
              return (
                <button
                  key={tabId}
                  type="button"
                  onClick={() => setActiveTab(tabId)}
                  className={`rounded-[4px] border-[1.5px] px-3.5 py-2 font-mono text-[11px] font-semibold tracking-[0.14em] uppercase transition ${
                    active
                      ? 'border-[#3875F6] bg-[#3875F6] text-white shadow-[3px_3px_0px_#F4F4F0]'
                      : 'border-[#F4F4F0]/80 bg-[#111116] text-[#F4F4F0] hover:border-[#3875F6] hover:text-[#3875F6]'
                  }`}
                >
                  {TAB_META[tabId].label}
                </button>
              );
            })}
          </nav>
        </section>

        {/* Active View */}
        {activeTab === 'studio' && (
          <InferenceStudio
            presets={presets}
            onPolicyUpdated={handlePolicyUpdated}
            onRunCompleted={() => setTelemetryRefresh((n) => n + 1)}
          />
        )}
        {activeTab === 'benchmark' && <BenchmarkArena />}
        {activeTab === 'rag' && <KnowledgeBase />}
        {activeTab === 'telemetry' && (
          <TelemetryOptimizer
            refreshSignal={telemetryRefresh}
            onPolicyUpdated={handlePolicyUpdated}
          />
        )}
      </main>

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        health={health}
        onUpdated={loadBootstrap}
      />
    </div>
  );
}

export default App;
