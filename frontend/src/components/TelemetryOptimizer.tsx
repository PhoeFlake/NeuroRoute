import React, { useEffect, useState } from 'react';
import {
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
} from 'recharts';
import { BrainCircuit, RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { PolicyState } from '../types';

interface Props {
  refreshSignal: number;
  onPolicyUpdated: (p: PolicyState) => void;
}

const TIER_COLORS: Record<string, string> = {
  small: '#34d399',
  medium: '#38bdf8',
  large: '#a78bfa',
};

export const TelemetryOptimizer: React.FC<Props> = ({ refreshSignal, onPolicyUpdated }) => {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const res = await api.getTelemetry(25);
    setData(res);
  };

  useEffect(() => {
    load();
  }, [refreshSignal]);

  const handleOptimize = async () => {
    setBusy(true);
    try {
      const p = await api.optimizePolicy();
      onPolicyUpdated(p);
      await load();
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    try {
      const p = await api.resetPolicy();
      onPolicyUpdated(p);
      await load();
    } finally {
      setBusy(false);
    }
  };

  if (!data) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-8 text-center text-xs text-slate-400">
        Loading self-optimizer telemetry...
      </div>
    );
  }

  const policy = data.policy as PolicyState;
  const tierDist = (data.tier_distribution || {}) as Record<string, number>;
  const pieData = Object.entries(tierDist).map(([name, value]) => ({ name, value }));
  const recentRuns = (data.recent_runs || []) as Array<Record<string, unknown>>;

  return (
    <div className="space-y-5">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
          <div className="font-mono text-[10px] uppercase text-slate-400">Adaptive Runs Logged</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-100">
            {String(data.total_adaptive_runs)}
          </div>
          <div className="font-mono text-[11px] text-cyan-400">
            Escalation rate: {String(data.escalation_rate_pct)}%
          </div>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
          <div className="font-mono text-[10px] uppercase text-slate-400">Avg Latency Savings</div>
          <div className="mt-1 font-mono text-2xl font-bold text-emerald-400">
            -{String(data.latency_savings_pct)}%
          </div>
          <div className="font-mono text-[11px] text-slate-400">
            {String(data.avg_latency_ms)}ms avg vs {String(data.avg_baseline_latency_ms)}ms
          </div>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
          <div className="font-mono text-[10px] uppercase text-slate-400">Cumulative Cost Saved</div>
          <div className="mt-1 font-mono text-2xl font-bold text-cyan-300">
            -{String(data.cost_savings_pct)}%
          </div>
          <div className="font-mono text-[11px] text-slate-400">
            ${Number(data.total_cost_usd || 0).toFixed(5)} spent
          </div>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
          <div className="font-mono text-[10px] uppercase text-slate-400">Policy Adaptations</div>
          <div className="mt-1 font-mono text-2xl font-bold text-amber-300">
            {policy.adaptation_count}
          </div>
          <div className="font-mono text-[11px] text-slate-400">
            Positive feedback: {(policy.positive_feedback_rate * 100).toFixed(0)}%
          </div>
        </div>
      </div>

      {/* Self-Optimizer Control Center + Tier Chart */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-5 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <BrainCircuit className="h-4 w-4 text-cyan-400" />
                Online Self-Optimizing Policy State
              </h3>
              <p className="mt-0.5 text-xs text-slate-400">
                Routing thresholds dynamically evolve from escalation outcomes and user feedback.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={handleOptimize}
                className="flex items-center gap-1.5 rounded-xl bg-cyan-500/20 px-3 py-1.5 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                Optimize Now
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={handleReset}
                className="flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-300 hover:border-slate-500"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono">
            <div className="rounded-xl bg-[#070b15] p-3">
              <div className="text-[10px] text-slate-500">SMALL → MED</div>
              <div className="mt-1 text-base font-bold text-emerald-300">
                {policy.small_to_medium_threshold.toFixed(3)}
              </div>
            </div>
            <div className="rounded-xl bg-[#070b15] p-3">
              <div className="text-[10px] text-slate-500">MED → LARGE</div>
              <div className="mt-1 text-base font-bold text-violet-300">
                {policy.medium_to_large_threshold.toFixed(3)}
              </div>
            </div>
            <div className="rounded-xl bg-[#070b15] p-3">
              <div className="text-[10px] text-slate-500">RAG COSINE</div>
              <div className="mt-1 text-base font-bold text-teal-300">
                {policy.rag_similarity_threshold.toFixed(2)}
              </div>
            </div>
            <div className="rounded-xl bg-[#070b15] p-3">
              <div className="text-[10px] text-slate-500">CONF GUARD</div>
              <div className="mt-1 text-base font-bold text-amber-300">
                {(policy.default_confidence_threshold * 100).toFixed(0)}%
              </div>
            </div>
          </div>

          <div className="mt-4">
            <div className="mb-2 font-mono text-[10px] uppercase text-slate-500">
              Live Policy Adaptation Audit Log
            </div>
            <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
              {[...policy.adaptation_log].reverse().map((entry, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-800/80 bg-[#070b15] px-3 py-2 text-[11px]"
                >
                  <div className="text-slate-200">{entry.event}</div>
                  <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                    {new Date(entry.timestamp).toLocaleTimeString()} · thresholds [
                    {entry.small_to_medium.toFixed(3)} / {entry.medium_to_large.toFixed(3)}]
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-5 lg:col-span-5">
          <div className="flex items-center justify-between">
            <h3 className="font-mono text-xs font-semibold uppercase text-slate-300">
              Initial Routing Tier Distribution
            </h3>
            <button
              type="button"
              onClick={load}
              className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
          {pieData.length === 0 ? (
            <div className="flex h-56 items-center justify-center text-xs text-slate-500">
              Run a few queries in Inference Studio to populate routing distribution.
            </div>
          ) : (
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={52}
                    outerRadius={82}
                    paddingAngle={4}
                  >
                    {pieData.map((entry) => (
                      <Cell key={entry.name} fill={TIER_COLORS[entry.name] || '#38bdf8'} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0b101d',
                      borderColor: '#334155',
                      fontSize: 12,
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
          <div className="flex justify-center gap-4 font-mono text-[11px]">
            {pieData.map((d) => (
              <span key={d.name} className="flex items-center gap-1.5 text-slate-300 uppercase">
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: TIER_COLORS[d.name] || '#38bdf8' }}
                />
                {d.name}: {d.value}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Recent Runs History */}
      <div className="overflow-hidden rounded-2xl border border-slate-800 bg-[#0b101d]">
        <div className="border-b border-slate-800 px-4 py-3 font-mono text-xs font-semibold uppercase text-slate-300">
          Recent Routed Executions ({recentRuns.length})
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#070b15] font-mono text-[10px] uppercase text-slate-400">
              <tr>
                <th className="px-4 py-2.5">Query</th>
                <th className="px-4 py-2.5">Tier</th>
                <th className="px-4 py-2.5">Escalated</th>
                <th className="px-4 py-2.5">Confidence</th>
                <th className="px-4 py-2.5">Latency</th>
                <th className="px-4 py-2.5">Tokens / Cost</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {recentRuns.map((r) => (
                <tr key={String(r.run_id)} className="hover:bg-slate-900/50">
                  <td className="max-w-sm truncate px-4 py-2.5 text-slate-200">
                    {String(r.query)}
                  </td>
                  <td className="px-4 py-2.5 font-mono uppercase text-cyan-300">
                    {String(r.initial_tier)}
                  </td>
                  <td className="px-4 py-2.5 font-mono">
                    {Number(r.escalations) > 0 ? (
                      <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-amber-300">
                        {String(r.escalations)}x
                      </span>
                    ) : (
                      <span className="text-slate-500">0</span>
                    )}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-emerald-300">
                    {(Number(r.confidence) * 100).toFixed(0)}%
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-300">
                    {Number(r.total_latency_ms).toFixed(0)} ms
                  </td>
                  <td className="px-4 py-2.5 font-mono text-slate-400">
                    {String(r.total_tokens)} tok · ${Number(r.total_cost_usd).toFixed(5)}
                  </td>
                </tr>
              ))}
              {recentRuns.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-center text-slate-500">
                    No queries logged yet. Execute a scenario in Inference Studio!
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
