import React, { useEffect, useState } from 'react';
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import { RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { PolicyState } from '../types';

interface Props {
  refreshSignal: number;
  onPolicyUpdated: (p: PolicyState) => void;
}

const TIER_COLORS: Record<string, string> = {
  small: '#F4F4F0',
  medium: '#3875F6',
  large: '#FF5436',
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
      <div className="brutal-card p-8 text-center font-mono text-xs uppercase text-[#A1A1AA]">
        LOADING SELF-OPTIMIZER TELEMETRY...
      </div>
    );
  }

  const policy = data.policy as PolicyState;
  const tierDist = (data.tier_distribution || {}) as Record<string, number>;
  const pieData = Object.entries(tierDist).map(([name, value]) => ({ name, value }));
  const recentRuns = (data.recent_runs || []) as Array<Record<string, unknown>>;

  return (
    <div className="space-y-7">
      {/* SECTION 01: ONLINE POLICY SELF-OPTIMIZER */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          01
        </div>
        <div className="flex-1 p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-xl font-black uppercase tracking-tight text-[#F4F4F0]">
                ONLINE SELF-OPTIMIZING POLICY
              </h2>
              <p className="mt-0.5 text-xs text-[#A1A1AA]">
                Thresholds dynamically evolve from escalation rates and human feedback.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={handleOptimize}
                className="brutal-btn-blue flex items-center gap-1.5 bg-[#3875F6] px-3.5 py-1.5 font-mono text-[11px] font-bold uppercase text-white disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                OPTIMIZE NOW
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={handleReset}
                className="brutal-btn-white flex items-center gap-1.5 px-3 py-1.5 font-mono text-[11px] font-bold uppercase text-[#F4F4F0]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                RESET
              </button>
            </div>
          </div>

          <div className="mt-5 grid grid-cols-2 gap-3.5 lg:grid-cols-4">
            <div className="brutal-card-sm p-3.5">
              <div className="font-mono text-[10px] uppercase text-[#8E8E9B]">ADAPTIVE RUNS</div>
              <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                {String(data.total_adaptive_runs)}
              </div>
              <div className="font-mono text-[10px] text-[#3875F6]">
                ESCALATION: {String(data.escalation_rate_pct)}%
              </div>
            </div>
            <div className="brutal-card-blue p-3.5">
              <div className="font-mono text-[10px] uppercase text-[#8E8E9B]">LATENCY SAVED</div>
              <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                -{String(data.latency_savings_pct)}%
              </div>
              <div className="font-mono text-[10px] text-[#A1A1AA]">
                {String(data.avg_latency_ms)}MS AVG
              </div>
            </div>
            <div className="brutal-card-sm p-3.5">
              <div className="font-mono text-[10px] uppercase text-[#8E8E9B]">COST SAVED</div>
              <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                -{String(data.cost_savings_pct)}%
              </div>
              <div className="font-mono text-[10px] text-[#A1A1AA]">
                ${Number(data.total_cost_usd || 0).toFixed(5)} SPENT
              </div>
            </div>
            <div className="brutal-card-orange p-3.5">
              <div className="font-mono text-[10px] uppercase text-[#8E8E9B]">ADAPTATIONS</div>
              <div className="mt-1 font-display text-2xl font-black text-[#F4F4F0]">
                {policy.adaptation_count}
              </div>
              <div className="font-mono text-[10px] text-[#FF5436]">
                POS FEEDBACK: {(policy.positive_feedback_rate * 100).toFixed(0)}%
              </div>
            </div>
          </div>

          {/* Learned Thresholds + Tier Pie */}
          <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-7">
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 font-mono">
                <div className="rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] p-3">
                  <div className="text-[10px] text-[#8E8E9B]">SMALL → MED</div>
                  <div className="mt-1 text-base font-bold text-[#F4F4F0]">
                    {policy.small_to_medium_threshold.toFixed(3)}
                  </div>
                </div>
                <div className="rounded-[4px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-3">
                  <div className="text-[10px] text-[#8E8E9B]">MED → LARGE</div>
                  <div className="mt-1 text-base font-bold text-[#3875F6]">
                    {policy.medium_to_large_threshold.toFixed(3)}
                  </div>
                </div>
                <div className="rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] p-3">
                  <div className="text-[10px] text-[#8E8E9B]">RAG COSINE</div>
                  <div className="mt-1 text-base font-bold text-[#F4F4F0]">
                    {policy.rag_similarity_threshold.toFixed(2)}
                  </div>
                </div>
                <div className="rounded-[4px] border-[1.5px] border-[#FF5436] bg-[#09090B] p-3">
                  <div className="text-[10px] text-[#8E8E9B]">CONF GUARD</div>
                  <div className="mt-1 text-base font-bold text-[#FF5436]">
                    {(policy.default_confidence_threshold * 100).toFixed(0)}%
                  </div>
                </div>
              </div>

              <div>
                <div className="mb-2 font-mono text-[10px] font-bold uppercase tracking-wider text-[#A1A1AA]">
                  POLICY ADAPTATION AUDIT LOG
                </div>
                <div className="max-h-48 space-y-2 overflow-y-auto pr-1">
                  {[...policy.adaptation_log].reverse().map((entry, idx) => (
                    <div
                      key={idx}
                      className="rounded-[4px] border border-[#F4F4F0]/25 bg-[#09090B] px-3 py-2 text-[11px]"
                    >
                      <div className="text-[#F4F4F0]">▪ {entry.event}</div>
                      <div className="mt-0.5 font-mono text-[10px] text-[#8E8E9B]">
                        {new Date(entry.timestamp).toLocaleTimeString()} · THRESHOLDS [
                        {entry.small_to_medium.toFixed(3)} / {entry.medium_to_large.toFixed(3)}]
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="rounded-[5px] border-[1.5px] border-[#F4F4F0]/40 bg-[#09090B] p-4 lg:col-span-5">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] font-bold uppercase text-[#F4F4F0]">
                  ROUTING TIER SPLIT
                </span>
                <button
                  type="button"
                  onClick={load}
                  className="rounded-[4px] border border-[#F4F4F0]/30 p-1 text-[#A1A1AA] hover:text-[#F4F4F0]"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
              </div>
              {pieData.length === 0 ? (
                <div className="flex h-52 items-center justify-center font-mono text-[11px] uppercase text-[#71717A]">
                  AWAITING ROUTED TRAFFIC
                </div>
              ) : (
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={pieData}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={50}
                        outerRadius={78}
                        paddingAngle={3}
                      >
                        {pieData.map((entry) => (
                          <Cell
                            key={entry.name}
                            fill={TIER_COLORS[entry.name] || '#3875F6'}
                            stroke="#09090B"
                            strokeWidth={2}
                          />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#111116',
                          border: '1.5px solid #F4F4F0',
                          fontSize: 12,
                        }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              )}
              <div className="flex justify-center gap-4 font-mono text-[10.5px] font-bold uppercase">
                {pieData.map((d) => (
                  <span key={d.name} className="flex items-center gap-1.5 text-[#F4F4F0]">
                    <span
                      className="h-2.5 w-2.5"
                      style={{ backgroundColor: TIER_COLORS[d.name] || '#3875F6' }}
                    />
                    {d.name}: {d.value}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* SECTION 02: EXECUTION AUDIT LOG */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          02
        </div>
        <div className="min-w-0 flex-1 p-5 sm:p-6">
          <h2 className="mb-4 font-display text-xl font-black uppercase tracking-tight text-[#F4F4F0]">
            RECENT ROUTED EXECUTIONS ({recentRuns.length})
          </h2>
          <div className="overflow-x-auto rounded-[5px] border-[1.5px] border-[#F4F4F0]/40 bg-[#09090B]">
            <table className="w-full text-left text-xs">
              <thead className="border-b-[1.5px] border-[#F4F4F0]/30 bg-[#111116] font-mono text-[10px] uppercase text-[#A1A1AA]">
                <tr>
                  <th className="px-4 py-2.5">QUERY</th>
                  <th className="px-4 py-2.5">TIER</th>
                  <th className="px-4 py-2.5">ESCALATED</th>
                  <th className="px-4 py-2.5">CONFIDENCE</th>
                  <th className="px-4 py-2.5">LATENCY</th>
                  <th className="px-4 py-2.5">TOKENS / COST</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F4F4F0]/15">
                {recentRuns.map((r) => (
                  <tr key={String(r.run_id)} className="hover:bg-[#15151C]">
                    <td className="max-w-sm truncate px-4 py-2.5 text-[#F4F4F0]">
                      {String(r.query)}
                    </td>
                    <td className="px-4 py-2.5 font-mono font-bold uppercase text-[#3875F6]">
                      {String(r.initial_tier)}
                    </td>
                    <td className="px-4 py-2.5 font-mono">
                      {Number(r.escalations) > 0 ? (
                        <span className="rounded-[3px] bg-[#FF5436] px-1.5 py-0.5 font-bold text-white">
                          {String(r.escalations)}X
                        </span>
                      ) : (
                        <span className="text-[#71717A]">0</span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 font-mono font-bold text-[#F4F4F0]">
                      {(Number(r.confidence) * 100).toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#D4D4D8]">
                      {Number(r.total_latency_ms).toFixed(0)} ms
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#A1A1AA]">
                      {String(r.total_tokens)} TOK · ${Number(r.total_cost_usd).toFixed(5)}
                    </td>
                  </tr>
                ))}
                {recentRuns.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-4 py-6 text-center font-mono text-xs text-[#71717A]">
                      NO QUERIES LOGGED YET. EXECUTE A SCENARIO IN INFERENCE STUDIO.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
