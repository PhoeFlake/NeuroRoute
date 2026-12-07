import React, { useEffect, useMemo, useState } from 'react';
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import { ChevronDown, ChevronRight, RotateCcw, Trash2 } from 'lucide-react';
import { api } from '../api';
import { clearLocalRuns, mergeTelemetryWithLocal } from '../localHistory';
import { formatLogDateTime, plainAuditMessage, tierLabel } from '../plainLanguage';
import type { PolicyState } from '../types';

interface Props {
  refreshSignal: number;
  onPolicyUpdated: (p: PolicyState) => void;
  onNavigateCompare?: () => void;
}

const TIER_COLORS: Record<string, string> = {
  small: '#F4F4F0',
  medium: '#3875F6',
  large: '#FF5436',
};

interface GroupedRun {
  query: string;
  count: number;
  latestTier: string;
  retriedCount: number;
  latestLatencyMs: number;
  latestCostUsd: number;
}

export const TelemetryOptimizer: React.FC<Props> = ({
  refreshSignal,
  onPolicyUpdated,
  onNavigateCompare,
}) => {
  const [data, setData] = useState<Record<string, unknown> | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const res = await api.getTelemetry(25);
    setData(mergeTelemetryWithLocal(res, 25));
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

  const handleClearHistory = async () => {
    setBusy(true);
    try {
      clearLocalRuns();
      const cleared = await api.clearTelemetryHistory();
      setData(cleared);
      if (cleared.policy) {
        onPolicyUpdated(cleared.policy as PolicyState);
      }
    } finally {
      setBusy(false);
    }
  };

  const recentRuns = (data?.recent_runs || []) as Array<Record<string, unknown>>;

  const groupedRuns = useMemo<GroupedRun[]>(() => {
    const map = new Map<string, GroupedRun>();
    for (const r of recentRuns) {
      const q = String(r.query || '').trim();
      const existing = map.get(q);
      const retried = Number(r.escalations || 0) > 0 ? 1 : 0;
      if (existing) {
        existing.count += 1;
        existing.retriedCount += retried;
      } else {
        map.set(q, {
          query: q,
          count: 1,
          latestTier: String(r.initial_tier || 'small'),
          retriedCount: retried,
          latestLatencyMs: Number(r.total_latency_ms || 0),
          latestCostUsd: Number(r.total_cost_usd || 0),
        });
      }
    }
    return Array.from(map.values());
  }, [recentRuns]);

  if (!data) {
    return (
      <div className="brutal-card p-8 text-center text-base text-[#A1A1AA]">
        Loading learning summary...
      </div>
    );
  }

  const policy = data.policy as PolicyState;
  const totalRuns = Number(data.total_adaptive_runs || 0);
  const tierDist = (data.tier_distribution || {}) as Record<string, number>;
  const fastCount = Number(tierDist.small || 0);
  const costSavedPct = Math.round(Number(data.cost_savings_pct || 0));
  const latencySavedPct = Math.round(Number(data.latency_savings_pct || 0));
  // Single consistent retry percentage computed from the exact same last-N window everywhere
  const retryPct = Math.round(Number(data.escalation_rate_pct || 0));

  const pieData = ['small', 'medium', 'large']
    .filter((tier) => Number(tierDist[tier] || 0) > 0)
    .map((tier) => ({
      tier,
      name: `${tierLabel(tier)} model`,
      value: Number(tierDist[tier] || 0),
    }));

  return (
    <div className="space-y-10">
      {/* Header Summary Card */}
      <section className="brutal-card p-6 sm:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="font-display text-3xl font-black text-[#F4F4F0]">Learning</h1>
            {totalRuns > 0 && (
              <div className="mt-1.5 font-mono text-xs text-[#A1A1AA]">
                Based on your last {totalRuns} {totalRuns === 1 ? 'question' : 'questions'}
              </div>
            )}
          </div>

          {totalRuns > 0 && (
            <button
              type="button"
              disabled={busy}
              onClick={handleClearHistory}
              className="brutal-btn-white flex items-center gap-2 px-4 py-2 font-sans text-sm font-semibold text-[#F4F4F0] disabled:opacity-50"
            >
              <Trash2 className="h-4 w-4 text-[#FF5436]" />
              Clear history
            </button>
          )}
        </div>

        {totalRuns === 0 ? (
          <p className="mt-4 text-base leading-relaxed text-[#A1A1AA]">
            Ask a few questions on the Ask screen first, then come back here to see which models
            NeuroRoute chose and how much you saved.
          </p>
        ) : (
          <p className="mt-4 text-base leading-relaxed text-[#F4F4F0]">
            {fastCount} of your last {totalRuns}{' '}
            {totalRuns === 1 ? 'question was' : 'questions were'} answered by the Fast model —{' '}
            <strong className="font-mono text-[#3875F6]">{costSavedPct}%</strong> cheaper
            (Estimated vs always-large).
          </p>
        )}

        <p className="mt-3 text-sm text-[#A1A1AA]">
          Want a controlled test instead of your own recent mix?{' '}
          {onNavigateCompare ? (
            <button
              type="button"
              onClick={onNavigateCompare}
              className="font-semibold text-[#3875F6] underline underline-offset-4 hover:text-white"
            >
              Use Compare
            </button>
          ) : (
            'Use Compare'
          )}{' '}
          to run the same 12 questions across every model.
        </p>
      </section>

      {/* Tight Stat Cards + 1 Donut Chart with Counts in Legend & Hover */}
      {totalRuns > 0 && (
        <section className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-5">
            <div className="brutal-card-blue p-5">
              <div className="font-mono text-xs text-[#A1A1AA]">Estimated vs always-large</div>
              <div className="mt-1.5 font-display text-4xl font-black text-[#F4F4F0]">
                <span className="font-mono">{costSavedPct}%</span> cheaper
              </div>
              <p className="mt-2 text-base text-[#D4D4D8]">
                Estimated cost savings compared to always using the large model.
              </p>
            </div>

            <div className="brutal-card p-5">
              <div className="font-mono text-xs text-[#A1A1AA]">Estimated vs always-large</div>
              <div className="mt-1.5 font-display text-4xl font-black text-[#F4F4F0]">
                <span className="font-mono">{latencySavedPct}%</span> faster
              </div>
              <p className="mt-2 text-base text-[#D4D4D8]">
                Estimated wait-time reduction compared to always using the large model.
              </p>
            </div>
          </div>

          <div className="brutal-card p-6 lg:col-span-7">
            <h2 className="font-display text-xl font-black text-[#F4F4F0]">
              Which models answered your questions
            </h2>
            <p className="mt-1 text-base text-[#A1A1AA]">
              Hover any slice to see the exact question count.
            </p>

            <div className="my-3 h-56">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={54}
                    outerRadius={86}
                    paddingAngle={3}
                  >
                    {pieData.map((entry) => (
                      <Cell
                        key={entry.tier}
                        fill={TIER_COLORS[entry.tier] || '#3875F6'}
                        stroke="#09090B"
                        strokeWidth={2}
                      />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(value: unknown, name: unknown) => [
                      `${value} ${Number(value) === 1 ? 'question' : 'questions'}`,
                      String(name),
                    ]}
                    contentStyle={{
                      backgroundColor: '#111116',
                      border: '1.5px solid #F4F4F0',
                      color: '#F4F4F0',
                      fontSize: 14,
                    }}
                    itemStyle={{ color: '#F4F4F0' }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>

            <div className="flex flex-wrap justify-center gap-5 text-sm">
              {pieData.map((d) => (
                <span key={d.tier} className="flex items-center gap-2 text-[#F4F4F0]">
                  <span
                    className="h-3 w-3 shrink-0"
                    style={{ backgroundColor: TIER_COLORS[d.tier] || '#3875F6' }}
                  />
                  <span>{d.name}</span>
                  <span className="font-mono text-[#A1A1AA]">({d.value})</span>
                </span>
              ))}
            </div>
          </div>
        </section>
      )}

      {/* Collapsed Advanced Section (Plain-Language Cutoffs, Dates on Audit Log, Grouped History) */}
      <section className="brutal-card p-6">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="flex w-full items-center justify-between text-left"
        >
          <span className="flex items-center gap-2.5 font-sans text-base font-bold text-[#F4F4F0]">
            {showAdvanced ? (
              <ChevronDown className="h-5 w-5 text-[#3875F6]" />
            ) : (
              <ChevronRight className="h-5 w-5 text-[#3875F6]" />
            )}
            Advanced
          </span>
          <span className="text-sm text-[#A1A1AA]">
            {showAdvanced ? 'Hide technical details' : 'Routing rules, change history, and recent questions'}
          </span>
        </button>

        {showAdvanced && (
          <div className="mt-6 space-y-8 border-t border-[#F4F4F0]/20 pt-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <p className="max-w-xl text-base text-[#D4D4D8]">
                {totalRuns > 0
                  ? `${retryPct}% of your last ${totalRuns} questions retried with a stronger model because the first answer looked unsure.`
                  : 'Ask a few questions first so NeuroRoute can measure retries and adjust routing.'}
              </p>
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleOptimize}
                  className="brutal-btn-primary px-4 py-2 font-sans text-sm font-semibold disabled:opacity-50"
                >
                  Adjust routing from recent results
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleReset}
                  className="brutal-btn-white flex items-center gap-1.5 px-3.5 py-2 font-sans text-sm font-semibold text-[#F4F4F0]"
                >
                  <RotateCcw className="h-4 w-4" />
                  Reset defaults
                </button>
              </div>
            </div>

            {/* Plain-Language Cutoffs */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B] p-4">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#F4F4F0]">Fast vs. Balanced cutoff</span>
                  <span className="font-mono text-sm font-bold text-[#F4F4F0]">
                    {policy.small_to_medium_threshold.toFixed(2)}
                  </span>
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-[#A1A1AA]">
                  Questions scored below this number start on the Fast model; more involved questions
                  start on the Balanced model.
                </p>
              </div>

              <div className="rounded-[5px] border border-[#3875F6] bg-[#09090B] p-4">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#F4F4F0]">Balanced vs. Powerful cutoff</span>
                  <span className="font-mono text-sm font-bold text-[#3875F6]">
                    {policy.medium_to_large_threshold.toFixed(2)}
                  </span>
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-[#A1A1AA]">
                  Questions scored above this number go straight to the Powerful model instead of
                  trying a lighter one first.
                </p>
              </div>

              <div className="rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B] p-4">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#F4F4F0]">Document search trigger</span>
                  <span className="font-mono text-sm font-bold text-[#F4F4F0]">
                    {policy.rag_similarity_threshold.toFixed(2)}
                  </span>
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-[#A1A1AA]">
                  When a question matches one of your documents above this score, NeuroRoute looks
                  up passages before answering.
                </p>
              </div>

              <div className="rounded-[5px] border border-[#FF5436] bg-[#09090B] p-4">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#F4F4F0]">Retry trigger</span>
                  <span className="font-mono text-sm font-bold text-[#FF5436]">
                    {(policy.default_confidence_threshold * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-[#A1A1AA]">
                  If the system is less sure than this percentage, it retries with a stronger model
                  and a second model that double-checks.
                </p>
              </div>
            </div>

            {/* Plain-Language Audit Log with Dates */}
            <div>
              <h3 className="mb-3 font-display text-lg font-bold text-[#F4F4F0]">
                Routing change history
              </h3>
              <div className="max-h-56 space-y-2.5 overflow-y-auto pr-1">
                {[...policy.adaptation_log].reverse().map((entry, idx) => (
                  <div
                    key={idx}
                    className="rounded-[4px] border border-[#F4F4F0]/20 bg-[#09090B] px-4 py-3"
                  >
                    <div className="text-base text-[#F4F4F0]">
                      {plainAuditMessage(entry.event)}
                    </div>
                    <div className="mt-1 font-mono text-xs text-[#8E8E9B]">
                      {formatLogDateTime(entry.timestamp)}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Grouped Recent Questions */}
            {groupedRuns.length > 0 && (
              <div>
                <h3 className="mb-3 font-display text-lg font-bold text-[#F4F4F0]">
                  Recent questions (grouped)
                </h3>
                <div className="overflow-x-auto rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B]">
                  <table className="w-full text-left text-sm">
                    <thead className="border-b border-[#F4F4F0]/25 bg-[#111116] font-mono text-xs text-[#A1A1AA]">
                      <tr>
                        <th className="px-4 py-3">Question</th>
                        <th className="px-4 py-3">Asked</th>
                        <th className="px-4 py-3">Starting model</th>
                        <th className="px-4 py-3">Retried</th>
                        <th className="px-4 py-3">Latest time</th>
                        <th className="px-4 py-3">Latest cost</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F4F4F0]/15">
                      {groupedRuns.map((g) => (
                        <tr key={g.query}>
                          <td className="max-w-sm truncate px-4 py-3 text-[#F4F4F0]">{g.query}</td>
                          <td className="px-4 py-3 font-mono text-[#F4F4F0]">
                            {g.count > 1 ? `×${g.count}` : '1'}
                          </td>
                          <td className="px-4 py-3 text-[#3875F6]">{tierLabel(g.latestTier)}</td>
                          <td className="px-4 py-3">
                            {g.retriedCount > 0 ? (
                              <span className="text-[#FF5436]">
                                Yes{g.count > 1 ? ` (${g.retriedCount})` : ''}
                              </span>
                            ) : (
                              <span className="text-[#8E8E9B]">No</span>
                            )}
                          </td>
                          <td className="px-4 py-3 font-mono text-[#D4D4D8]">
                            {g.latestLatencyMs.toFixed(0)} ms
                          </td>
                          <td className="px-4 py-3 font-mono text-[#A1A1AA]">
                            ${g.latestCostUsd.toFixed(5)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
