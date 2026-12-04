import React, { useState } from 'react';
import { AlertTriangle, Check, ChevronDown, ChevronRight, Loader2, X } from 'lucide-react';
import { api } from '../api';
import { tierLabel } from '../plainLanguage';
import type { HealthResponse } from '../types';

interface Props {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  isTruthfullyLive: boolean;
  onUpdated: () => Promise<void>;
}

export const SettingsModal: React.FC<Props> = ({
  open,
  onClose,
  health,
  isTruthfullyLive,
  onUpdated,
}) => {
  const [apiKey, setApiKey] = useState('');
  const [forceSim, setForceSim] = useState(health?.force_simulation ?? false);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  if (!open) return null;

  const handleTest = async () => {
    setTesting(true);
    setMsg(null);
    try {
      const res = await api.testConnection(apiKey);
      setMsg({ ok: res.ok, text: res.message });
    } catch {
      setMsg({
        ok: false,
        text: 'Could not reach the local NeuroRoute server to test the key.',
      });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setMsg(null);
    try {
      const res = await api.updateSettings(apiKey, forceSim);
      await onUpdated();
      setMsg({
        ok: true,
        text:
          res.execution_mode === 'live_groq'
            ? 'Saved. Connected to Groq for live answers.'
            : 'Saved. Switched to Demo mode (simulated answers, no API cost).',
      });
      setApiKey('');
    } catch {
      setMsg({ ok: false, text: 'Could not save connection settings.' });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
      <div className="brutal-card w-full max-w-xl p-6 sm:p-8">
        <div className="flex items-center justify-between border-b border-[#F4F4F0]/25 pb-4">
          <h3 className="font-display text-2xl font-black text-[#F4F4F0]">
            Connection settings
          </h3>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="rounded-[4px] border border-[#F4F4F0]/50 p-1.5 text-[#F4F4F0] hover:border-[#F4F4F0]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="mt-4 text-base text-[#D4D4D8]">
          Current status:{' '}
          <strong className={isTruthfullyLive ? 'text-[#3875F6]' : 'text-[#FF5436]'}>
            {isTruthfullyLive ? 'Live (Groq connected)' : 'Demo mode (no key)'}
          </strong>
        </p>

        <form onSubmit={handleSave} className="mt-5 space-y-4">
          <div>
            <label className="block font-mono text-xs text-[#A1A1AA]">Groq API key</label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={
                health?.has_groq_key
                  ? 'Key saved — paste a new key to replace it'
                  : 'Paste your gsk_... key here'
              }
              className="mt-2 w-full rounded-[5px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] px-4 py-3 font-mono text-sm text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
            />
          </div>

          <label className="flex items-center gap-3 text-base text-[#D4D4D8]">
            <input
              type="checkbox"
              checked={forceSim}
              onChange={(e) => setForceSim(e.target.checked)}
              className="h-4 w-4 accent-[#FF5436]"
            />
            Use Demo mode (simulated answers, no API cost)
          </label>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              type="submit"
              disabled={saving}
              className="brutal-btn-primary px-5 py-2.5 font-sans text-sm font-semibold disabled:opacity-50"
            >
              {saving ? 'Saving...' : 'Save connection'}
            </button>

            <button
              type="button"
              disabled={testing}
              onClick={handleTest}
              className="brutal-btn-white flex items-center gap-2 px-4 py-2.5 font-sans text-sm font-semibold text-[#F4F4F0] disabled:opacity-50"
            >
              {testing && <Loader2 className="h-4 w-4 animate-spin text-[#3875F6]" />}
              <span>{testing ? 'Testing...' : 'Test connection'}</span>
            </button>
          </div>

          {msg && (
            <div
              className={`flex items-center gap-2.5 rounded-[5px] border-[1.5px] bg-[#09090B] px-4 py-3 text-base text-[#F4F4F0] ${
                msg.ok ? 'border-[#3875F6]' : 'border-[#FF5436]'
              }`}
            >
              {msg.ok ? (
                <Check className="h-4 w-4 shrink-0 text-[#3875F6]" />
              ) : (
                <AlertTriangle className="h-4 w-4 shrink-0 text-[#FF5436]" />
              )}
              <span>{msg.text}</span>
            </div>
          )}
        </form>

        {health && (
          <div className="mt-6 border-t border-[#F4F4F0]/20 pt-4">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex items-center gap-2 font-sans text-sm font-medium text-[#A1A1AA] hover:text-[#F4F4F0]"
            >
              {showAdvanced ? (
                <ChevronDown className="h-4 w-4" />
              ) : (
                <ChevronRight className="h-4 w-4" />
              )}
              Advanced: View underlying models
            </button>

            {showAdvanced && (
              <div className="mt-3 max-h-52 overflow-y-auto rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B]">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#F4F4F0]/20 bg-[#111116] font-mono text-[#A1A1AA]">
                    <tr>
                      <th className="px-3 py-2">Role</th>
                      <th className="px-3 py-2">Model name</th>
                      <th className="px-3 py-2">Price per 1M tokens</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F4F4F0]/15 font-mono text-[#F4F4F0]">
                    {health.models.map((m) => (
                      <tr key={m.tier}>
                        <td className="px-3 py-2 text-[#3875F6]">{tierLabel(m.tier)}</td>
                        <td className="px-3 py-2">{m.model_id}</td>
                        <td className="px-3 py-2">
                          {m.audio_cost_per_hour
                            ? `$${m.audio_cost_per_hour}/hr`
                            : `$${m.input_cost_per_1m} in / $${m.output_cost_per_1m} out`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
