import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Check, Copy, Loader2, PlayCircle, TrendingDown } from 'lucide-react';
import { api } from '../api';
import type { BenchmarkSummary } from '../types';

export const BenchmarkArena: React.FC = () => {
  const [summary, setSummary] = useState<BenchmarkSummary | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.runBenchmark();
      setSummary(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark failed');
    } finally {
      setRunning(false);
    }
  };

  const copyChecklistMetrics = () => {
    if (!summary) return;
    const text = [
      `NeuroRoute SNH'26 Benchmark Summary (${summary.execution_mode}, ${summary.total_cases} cases)`,
      `- Avg Latency: NeuroRoute ${summary.adaptive_avg_latency_ms}ms vs Fixed Large ${summary.fixed_large_avg_latency_ms}ms (-${summary.latency_reduction_vs_large_pct}%)`,
      `- Total Cost: NeuroRoute $${summary.adaptive_total_cost_usd.toFixed(6)} vs Fixed Large $${summary.fixed_large_total_cost_usd.toFixed(6)} (-${summary.cost_reduction_vs_large_pct}%)`,
      `- Total Tokens: NeuroRoute ${summary.adaptive_total_tokens} vs Fixed Large ${summary.fixed_large_total_tokens} (-${summary.token_reduction_vs_large_pct}%)`,
      `- Accuracy: NeuroRoute ${summary.adaptive_accuracy_pct}% vs Fixed Small ${summary.fixed_small_accuracy_pct}% (+${summary.accuracy_gain_vs_small_pct} pts) vs Fixed Large ${summary.fixed_large_accuracy_pct}%`,
      `- Auto-Escalation Rate: ${summary.escalation_rate_pct}%`,
    ].join('\n');
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const latencyChartData = summary
    ? [
        {
          pipeline: 'FIXED 8B',
          'Avg Latency (ms)': summary.fixed_small_avg_latency_ms,
          'Accuracy (%)': summary.fixed_small_accuracy_pct,
        },
        {
          pipeline: 'NEUROROUTE',
          'Avg Latency (ms)': summary.adaptive_avg_latency_ms,
          'Accuracy (%)': summary.adaptive_accuracy_pct,
        },
        {
          pipeline: 'FIXED 120B',
          'Avg Latency (ms)': summary.fixed_large_avg_latency_ms,
          'Accuracy (%)': summary.fixed_large_accuracy_pct,
        },
      ]
    : [];

  const tokenChartData = summary
    ? [
        { pipeline: 'FIXED 8B', Tokens: summary.fixed_small_total_tokens },
        { pipeline: 'NEUROROUTE', Tokens: summary.adaptive_total_tokens },
        { pipeline: 'FIXED 120B', Tokens: summary.fixed_large_total_tokens },
      ]
    : [];

  return (
    <div className="space-y-7">
      {/* SECTION 01: BENCHMARK LAUNCHER */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          01
        </div>
        <div className="flex-1 p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="font-display text-xl font-black uppercase tracking-tight text-[#F4F4F0]">
                12-CASE MULTI-PIPELINE BENCHMARK
              </h2>
              <p className="mt-1 max-w-xl text-xs text-[#A1A1AA]">
                Executes Easy QA, Enterprise RAG, Deterministic Tools, Cognitive Escalation Traps,
                and High-Risk Clinical queries across all 3 pipelines side-by-side.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              {summary && (
                <button
                  type="button"
                  onClick={copyChecklistMetrics}
                  className="brutal-btn-white flex items-center gap-1.5 px-3.5 py-2 font-mono text-[11px] font-bold uppercase text-[#F4F4F0]"
                >
                  {copied ? (
                    <Check className="h-3.5 w-3.5 text-[#3875F6]" />
                  ) : (
                    <Copy className="h-3.5 w-3.5 text-[#3875F6]" />
                  )}
                  {copied ? 'COPIED FOR PPT' : "COPY SNH'26 STATS"}
                </button>
              )}
              <button
                type="button"
                disabled={running}
                onClick={handleRun}
                className="brutal-btn-blue flex items-center gap-2 bg-[#3875F6] px-4 py-2 font-mono text-xs font-bold uppercase tracking-wider text-white disabled:opacity-50"
              >
                {running ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <PlayCircle className="h-4 w-4" />
                )}
                {running ? 'RUNNING 36 EVALUATIONS...' : 'RUN BENCHMARK SUITE'}
              </button>
            </div>
          </div>

          {error && (
            <div className="mt-4 brutal-card-orange px-4 py-2.5 font-mono text-xs text-[#FF5436]">
              ERROR // {error}
            </div>
          )}

          {!summary && !running && (
            <div className="mt-5 rounded-[5px] border-[1.5px] border-dashed border-[#F4F4F0]/35 bg-[#09090B] p-10 text-center">
              <TrendingDown className="mx-auto h-8 w-8 text-[#3875F6]" />
              <div className="mt-3 font-display text-base font-black uppercase text-[#F4F4F0]">
                READY TO PROVE MEASURABLE IMPROVEMENT
              </div>
              <p className="mt-1 font-mono text-[11px] text-[#8E8E9B]">
                Run the suite to measure latency savings, USD cost reduction, token savings, and
                accuracy delta vs. fixed baselines.
              </p>
            </div>
          )}

          {summary && (
            <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="brutal-card-blue p-4">
                <span className="inline-block rounded-[3px] bg-[#3875F6] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                  LATENCY SAVED
                </span>
                <div className="mt-2 font-display text-3xl font-black text-[#F4F4F0]">
                  -{summary.latency_reduction_vs_large_pct}%
                </div>
                <div className="mt-1 font-mono text-[10.5px] text-[#A1A1AA]">
                  {summary.adaptive_avg_latency_ms}ms vs {summary.fixed_large_avg_latency_ms}ms
                </div>
              </div>

              <div className="brutal-card-sm p-4">
                <span className="inline-block rounded-[3px] bg-[#F4F4F0] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-[#09090B]">
                  COST REDUCED
                </span>
                <div className="mt-2 font-display text-3xl font-black text-[#F4F4F0]">
                  -{summary.cost_reduction_vs_large_pct}%
                </div>
                <div className="mt-1 font-mono text-[10.5px] text-[#A1A1AA]">
                  ${summary.adaptive_total_cost_usd.toFixed(5)} vs $
                  {summary.fixed_large_total_cost_usd.toFixed(5)}
                </div>
              </div>

              <div className="brutal-card-sm p-4">
                <span className="inline-block rounded-[3px] border border-[#F4F4F0] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-[#F4F4F0]">
                  TOKENS SAVED
                </span>
                <div className="mt-2 font-display text-3xl font-black text-[#F4F4F0]">
                  -{summary.token_reduction_vs_large_pct}%
                </div>
                <div className="mt-1 font-mono text-[10.5px] text-[#A1A1AA]">
                  {summary.adaptive_total_tokens.toLocaleString()} vs{' '}
                  {summary.fixed_large_total_tokens.toLocaleString()} TOK
                </div>
              </div>

              <div className="brutal-card-orange p-4">
                <span className="inline-block rounded-[3px] bg-[#FF5436] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                  ACCURACY GAIN
                </span>
                <div className="mt-2 font-display text-3xl font-black text-[#F4F4F0]">
                  {summary.adaptive_accuracy_pct}%
                </div>
                <div className="mt-1 font-mono text-[10.5px] text-[#A1A1AA]">
                  +{summary.accuracy_gain_vs_small_pct} PTS VS FIXED 8B (
                  {summary.fixed_small_accuracy_pct}%)
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {summary && (
        <>
          {/* SECTION 02: CHARTS */}
          <div className="brutal-card flex overflow-hidden">
            <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
              02
            </div>
            <div className="flex-1 p-5 sm:p-6">
              <h2 className="mb-4 font-display text-xl font-black uppercase tracking-tight text-[#F4F4F0]">
                COMPARATIVE TELEMETRY CHARTS
              </h2>
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <div className="rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-4 shadow-[4px_4px_0px_#3875F6]">
                  <div className="mb-3 font-mono text-[11px] font-bold uppercase text-[#F4F4F0]">
                    AVERAGE LATENCY (MS) VS ACCURACY (%)
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={latencyChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#23232C" />
                        <XAxis dataKey="pipeline" stroke="#A1A1AA" fontSize={11} />
                        <YAxis yAxisId="left" stroke="#3875F6" fontSize={11} />
                        <YAxis
                          yAxisId="right"
                          orientation="right"
                          domain={[0, 100]}
                          stroke="#F4F4F0"
                          fontSize={11}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#111116',
                            border: '1.5px solid #F4F4F0',
                            fontSize: 12,
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar yAxisId="left" dataKey="Avg Latency (ms)" fill="#3875F6" />
                        <Bar yAxisId="right" dataKey="Accuracy (%)" fill="#F4F4F0" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#09090B] p-4 shadow-[4px_4px_0px_#FF5436]">
                  <div className="mb-3 font-mono text-[11px] font-bold uppercase text-[#F4F4F0]">
                    TOTAL COMPUTE FOOTPRINT (TOKENS / 12 QUERIES)
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={tokenChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#23232C" />
                        <XAxis dataKey="pipeline" stroke="#A1A1AA" fontSize={11} />
                        <YAxis stroke="#FF5436" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#111116',
                            border: '1.5px solid #FF5436',
                            fontSize: 12,
                          }}
                        />
                        <Bar dataKey="Tokens" fill="#FF5436" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* SECTION 03: PER-CASE BREAKDOWN TABLE */}
          <div className="brutal-card flex overflow-hidden">
            <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
              03
            </div>
            <div className="min-w-0 flex-1 p-5 sm:p-6">
              <h2 className="mb-4 font-display text-xl font-black uppercase tracking-tight text-[#F4F4F0]">
                PER-QUERY DYNAMIC ROUTING BREAKDOWN
              </h2>
              <div className="overflow-x-auto rounded-[5px] border-[1.5px] border-[#F4F4F0]/40 bg-[#09090B]">
                <table className="w-full text-left text-xs">
                  <thead className="border-b-[1.5px] border-[#F4F4F0]/30 bg-[#111116] font-mono text-[10px] uppercase text-[#A1A1AA]">
                    <tr>
                      <th className="px-4 py-2.5">CASE</th>
                      <th className="px-4 py-2.5">CATEGORY</th>
                      <th className="px-4 py-2.5">NEUROROUTE DAG PATH</th>
                      <th className="px-4 py-2.5">ADAPTIVE</th>
                      <th className="px-4 py-2.5">FIXED 8B</th>
                      <th className="px-4 py-2.5">FIXED 120B</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#F4F4F0]/15">
                    {summary.cases.map((c) => (
                      <tr key={c.case_id} className="hover:bg-[#15151C]">
                        <td className="px-4 py-2.5 font-mono font-bold text-[#3875F6]">
                          {c.case_id}
                        </td>
                        <td className="px-4 py-2.5">
                          <span className="rounded-[3px] border border-[#F4F4F0]/40 px-2 py-0.5 font-mono text-[10px] uppercase text-[#F4F4F0]">
                            {c.category}
                          </span>
                        </td>
                        <td className="max-w-xs px-4 py-2.5">
                          <div className="flex flex-wrap gap-1">
                            {c.adaptive_path.map((step, i) => (
                              <span
                                key={i}
                                className={`rounded-[3px] px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                  step.startsWith('Escalated')
                                    ? 'bg-[#FF5436] text-white'
                                    : 'border border-[#F4F4F0]/25 bg-[#111116] text-[#D4D4D8]'
                                }`}
                              >
                                {step}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td className="px-4 py-2.5 font-mono font-semibold">
                          <span className="text-[#3875F6]">{c.adaptive_latency_ms.toFixed(0)}ms</span>{' '}
                          · <span className="text-[#F4F4F0]">{(c.adaptive_score * 100).toFixed(0)}%</span>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[#A1A1AA]">
                          {c.fixed_small_latency_ms.toFixed(0)}ms ·{' '}
                          <span className={c.fixed_small_score < 0.7 ? 'text-[#FF5436] font-bold' : ''}>
                            {(c.fixed_small_score * 100).toFixed(0)}%
                          </span>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[#A1A1AA]">
                          {c.fixed_large_latency_ms.toFixed(0)}ms ·{' '}
                          {(c.fixed_large_score * 100).toFixed(0)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
