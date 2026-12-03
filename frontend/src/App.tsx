import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  GitBranch,
  Settings,
} from 'lucide-react';
import { api } from './api';
import { BenchmarkArena } from './components/BenchmarkArena';
import { InferenceStudio } from './components/InferenceStudio';
import { KnowledgeBase } from './components/KnowledgeBase';
import { SettingsModal } from './components/SettingsModal';
import { TelemetryOptimizer } from './components/TelemetryOptimizer';
import type { HealthResponse, PolicyState, PresetItem } from './types';

type Tab = 'studio' | 'benchmark' | 'rag' | 'telemetry';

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

  const navItems: Array<{ id: Tab; label: string; icon: React.ReactNode }> = [
    { id: 'studio', label: 'Inference Studio', icon: <GitBranch className="h-4 w-4" /> },
    { id: 'benchmark', label: 'Benchmark Arena', icon: <BarChart3 className="h-4 w-4" /> },
    { id: 'rag', label: 'Knowledge Base (RAG)', icon: <Database className="h-4 w-4" /> },
    { id: 'telemetry', label: 'Self-Optimizer & Logs', icon: <Activity className="h-4 w-4" /> },
  ];

  const isLive = health?.execution_mode === 'live_groq';

  return (
    <div className="min-h-screen bg-[#060911] text-slate-100">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#060911]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 shadow-lg shadow-cyan-500/20">
              <Cpu className="h-5 w-5 text-slate-950" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-tight text-white">NeuroRoute</h1>
                <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                  SNH&apos;26 AI TRACK
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Self-Optimizing AI Inference Architecture · Groq LPU Multi-Tier DAG Engine
              </p>
            </div>
          </div>

          {/* Center Tabs */}
          <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-[#0b101d] p-1">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  activeTab === item.id
                    ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-500/30'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {item.icon}
                <span className="hidden md:inline">{item.label}</span>
              </button>
            ))}
          </nav>

          {/* Engine Mode Pill & Settings */}
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className={`flex items-center gap-2 rounded-xl border px-3 py-1.5 font-mono text-[11px] transition ${
              isLive
                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20'
                : 'border-amber-500/40 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20'
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isLive ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            />
            <span>{isLive ? 'LIVE GROQ LPU' : 'SIMULATION MODE'}</span>
            <Settings className="h-3.5 w-3.5 opacity-80" />
          </button>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto max-w-7xl px-4 py-6">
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
