import React, { useState } from 'react';
import { CheckCircle2, KeyRound, Server, X } from 'lucide-react';
import { api } from '../api';
import type { HealthResponse } from '../types';

interface Props {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  onUpdated: () => Promise<void>;
}

export const SettingsModal: React.FC<Props> = ({ open, onClose, health, onUpdated }) => {
  const [apiKey, setApiKey] = useState('');
  const [forceSim, setForceSim] = useState(health?.force_simulation ?? false);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  if (!open) return null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setMsg(null);
    try {
      const res = await api.updateSettings(apiKey, forceSim);
      await onUpdated();
      setMsg(
        res.execution_mode === 'live_groq'
          ? `Connected to Groq LPU (${res.verified_live_models_count} live models verified).`
          : 'Switched to Deterministic Offline Simulation Mode.'
      );
      setApiKey('');
    } catch (err) {
      setMsg(err instanceof Error ? err.message : 'Failed to update settings');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-2xl rounded-2xl border border-slate-700 bg-[#0b101d] p-6 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <KeyRound className="h-5 w-5 text-cyan-400" />
            <h3 className="text-base font-semibold text-slate-100">
              Groq LPU Engine &amp; Model Registry
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSave} className="mt-4 space-y-3">
          <div>
            <label className="block text-xs font-medium text-slate-300">
              Groq API Key (`gsk_...`) — stored in runtime memory only
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={
                health?.has_groq_key
                  ? 'API key already configured (paste new key to replace)'
                  : 'gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx'
              }
              className="mt-1.5 w-full rounded-xl border border-slate-700 bg-[#070b15] px-3.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={forceSim}
              onChange={(e) => setForceSim(e.target.checked)}
              className="accent-cyan-400"
            />
            Force Offline Simulation Mode (zero API spend, deterministic demo timings)
          </label>

          <div className="flex items-center justify-between pt-1">
            <span className="font-mono text-[11px] text-slate-400">
              Current Mode:{' '}
              <strong
                className={
                  health?.execution_mode === 'live_groq' ? 'text-emerald-400' : 'text-amber-300'
                }
              >
                {health?.execution_mode === 'live_groq' ? 'LIVE GROQ LPU' : 'SIMULATION'}
              </strong>
            </span>
            <button
              type="submit"
              disabled={saving}
              className="rounded-xl bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              {saving ? 'Applying...' : 'Save & Verify Connection'}
            </button>
          </div>
          {msg && (
            <div className="flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-300">
              <CheckCircle2 className="h-4 w-4 shrink-0" />
              {msg}
            </div>
          )}
        </form>

        {/* Active Model Tiers Table */}
        {health && (
          <div className="mt-5 border-t border-slate-800 pt-4">
            <div className="mb-2 flex items-center gap-1.5 font-mono text-[11px] uppercase text-slate-400">
              <Server className="h-3.5 w-3.5 text-cyan-400" />
              Configured Multi-Tier Groq LPU Fleet ({health.models.length} Models)
            </div>
            <div className="max-h-52 overflow-y-auto rounded-xl border border-slate-800">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="bg-[#070b15] text-slate-400">
                  <tr>
                    <th className="px-3 py-2">Tier</th>
                    <th className="px-3 py-2">Model ID</th>
                    <th className="px-3 py-2">Speed</th>
                    <th className="px-3 py-2">Pricing (1M in / out)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/80 text-slate-300">
                  {health.models.map((m) => (
                    <tr key={m.tier}>
                      <td className="px-3 py-2 uppercase text-cyan-300">{m.tier}</td>
                      <td className="px-3 py-2">{m.model_id}</td>
                      <td className="px-3 py-2 text-slate-400">
                        {m.avg_tps ? `${m.avg_tps} tok/s` : 'Real-time'}
                      </td>
                      <td className="px-3 py-2 text-emerald-300">
                        {m.audio_cost_per_hour
                          ? `$${m.audio_cost_per_hour}/hr`
                          : `$${m.input_cost_per_1m} / $${m.output_cost_per_1m}`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
