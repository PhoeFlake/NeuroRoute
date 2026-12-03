import React, { useState } from 'react';
import { Check, KeyRound, Server, X } from 'lucide-react';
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
          ? `CONNECTED TO GROQ LPU (${res.verified_live_models_count} LIVE MODELS VERIFIED)`
          : 'SWITCHED TO OFFLINE SIMULATION MODE'
      );
      setApiKey('');
    } catch (err) {
      setMsg(err instanceof Error ? err.message : 'Failed to update settings');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
      <div className="brutal-card w-full max-w-2xl p-6">
        <div className="flex items-center justify-between border-b-[1.5px] border-[#F4F4F0]/30 pb-3.5">
          <div className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-[4px] bg-[#3875F6] text-white">
              <KeyRound className="h-4 w-4" />
            </span>
            <h3 className="font-display text-lg font-black uppercase tracking-tight text-[#F4F4F0]">
              GROQ LPU ENGINE &amp; MODEL FLEET
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-[4px] border border-[#F4F4F0]/50 p-1 text-[#F4F4F0] hover:border-[#F4F4F0]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSave} className="mt-4 space-y-3.5">
          <div>
            <label className="block font-mono text-[11px] uppercase tracking-wider text-[#A1A1AA]">
              GROQ API KEY (gsk_...) — RUNTIME MEMORY ONLY
            </label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={
                health?.has_groq_key
                  ? 'API KEY CONFIGURED (PASTE NEW KEY TO REPLACE)'
                  : 'gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx'
              }
              className="mt-1.5 w-full rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] px-3.5 py-2 font-mono text-xs text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
            />
          </div>

          <label className="flex items-center gap-2 font-mono text-[11px] uppercase text-[#D4D4D8]">
            <input
              type="checkbox"
              checked={forceSim}
              onChange={(e) => setForceSim(e.target.checked)}
              className="accent-[#FF5436]"
            />
            FORCE OFFLINE SIMULATION MODE (ZERO API SPEND)
          </label>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <span className="font-mono text-[11px] uppercase text-[#A1A1AA]">
              ACTIVE MODE:{' '}
              <strong
                className={
                  health?.execution_mode === 'live_groq' ? 'text-[#3875F6]' : 'text-[#FF5436]'
                }
              >
                {health?.execution_mode === 'live_groq' ? 'LIVE GROQ LPU' : 'SIMULATION'}
              </strong>
            </span>
            <button
              type="submit"
              disabled={saving}
              className="brutal-btn-blue bg-[#3875F6] px-4 py-2 font-mono text-xs font-bold uppercase tracking-wider text-white disabled:opacity-50"
            >
              {saving ? 'VERIFYING...' : 'SAVE & CONNECT'}
            </button>
          </div>
          {msg && (
            <div className="flex items-center gap-2 rounded-[4px] border-[1.5px] border-[#3875F6] bg-[#09090B] px-3 py-2 font-mono text-[11px] text-[#F4F4F0]">
              <Check className="h-4 w-4 shrink-0 text-[#3875F6]" />
              {msg}
            </div>
          )}
        </form>

        {health && (
          <div className="mt-5 border-t-[1.5px] border-[#F4F4F0]/25 pt-4">
            <div className="mb-2.5 flex items-center gap-1.5 font-mono text-[11px] font-bold uppercase tracking-wider text-[#F4F4F0]">
              <Server className="h-3.5 w-3.5 text-[#3875F6]" />
              CONFIGURED MULTI-TIER GROQ FLEET ({health.models.length} MODELS)
            </div>
            <div className="max-h-52 overflow-y-auto rounded-[4px] border-[1.5px] border-[#F4F4F0]/40 bg-[#09090B]">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="border-b border-[#F4F4F0]/25 bg-[#111116] text-[10px] uppercase text-[#A1A1AA]">
                  <tr>
                    <th className="px-3 py-2">TIER</th>
                    <th className="px-3 py-2">MODEL ID</th>
                    <th className="px-3 py-2">THROUGHPUT</th>
                    <th className="px-3 py-2">PRICING</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#F4F4F0]/15 text-[#F4F4F0]">
                  {health.models.map((m) => (
                    <tr key={m.tier}>
                      <td className="px-3 py-2 font-bold uppercase text-[#3875F6]">{m.tier}</td>
                      <td className="px-3 py-2">{m.model_id}</td>
                      <td className="px-3 py-2 text-[#A1A1AA]">
                        {m.avg_tps ? `${m.avg_tps} TOK/S` : 'REAL-TIME'}
                      </td>
                      <td className="px-3 py-2 text-[#F4F4F0]">
                        {m.audio_cost_per_hour
                          ? `$${m.audio_cost_per_hour}/HR`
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
