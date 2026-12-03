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
import { Check, Copy, Loader2, PlayCircle, TrendingDown, Trophy } from 'lucide-react';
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
          pipeline: 'Fixed Small (8B)',
          'Avg Latency (ms)': summary.fixed_small_avg_latency_ms,
          'Accuracy (%)': summary.fixed_small_accuracy_pct,
        },
        {
          pipeline: 'NeuroRoute Adaptive',
          'Avg Latency (ms)': summary.adaptive_avg_latency_ms,
          'Accuracy (%)': summary.adaptive_accuracy_pct,
        },
        {
          pipeline: 'Fixed Large (120B+RAG+Ver)',
          'Avg Latency (ms)': summary.fixed_large_avg_latency_ms,
          'Accuracy (%)': summary.fixed_large_accuracy_pct,
        },
      ]
    : [];

  const tokenChartData = summary
    ? [
        { pipeline: 'Fixed Small', Tokens: summary.fixed_small_total_tokens },
        { pipeline: 'NeuroRoute', Tokens: summary.adaptive_total_tokens },
        { pipeline: 'Fixed Large', Tokens: summary.fixed_large_total_tokens },
      ]
    : [];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-[#0b101d] p-5">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <Trophy className="h-5 w-5 text-amber-400" />
            Adaptive vs. Fixed Pipeline Benchmark Arena
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Evaluates 12 curated multi-category queries (Easy QA, Enterprise RAG, Quantitative
            Tools, Cognitive Escalation Traps, and High-Risk Clinical Verification) across all 3
            architectures side-by-side.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          {summary && (
            <button
              type="button"
              onClick={copyChecklistMetrics}
              className="flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50"
            >
              {copied ? (
                <Check className="h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="h-3.5 w-3.5 text-cyan-400" />
              )}
              {copied ? 'Copied for PPT!' : "Copy SNH'26 Checklist Stats"}
            </button>
          )}
          <button
            type="button"
            disabled={running}
            onClick={handleRun}
            className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-cyan-500/20 hover:brightness-110 disabled:opacity-50"
          >
            {running ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <PlayCircle className="h-4 w-4" />
            )}
            {running ? 'Running 36 Evaluations...' : 'Run Full 12-Case Benchmark'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {!summary && !running && (
        <div className="rounded-2xl border border-dashed border-slate-800 bg-[#080d18] p-12 text-center">
          <TrendingDown className="mx-auto h-9 w-9 text-cyan-400/70" />
          <p className="mt-3 text-sm font-medium text-slate-200">
            Click &ldquo;Run Full 12-Case Benchmark&rdquo; to prove measurable improvement over
            fixed pipelines
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Measures latency reduction, USD cost savings, token reduction, accuracy gain, and
            automatic escalation effectiveness.
          </p>
        </div>
      )}

      {summary && (
        <>
          {/* Hero Savings Cards */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-emerald-500/30 bg-emerald-950/20 p-4">
              <div className="font-mono text-[11px] uppercase text-emerald-300">
                Latency Saved vs Fixed Large
              </div>
              <div className="mt-1 font-mono text-3xl font-bold text-emerald-300">
                -{summary.latency_reduction_vs_large_pct}%
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-400">
                {summary.adaptive_avg_latency_ms}ms avg vs {summary.fixed_large_avg_latency_ms}ms
              </div>
            </div>

            <div className="rounded-2xl border border-cyan-500/30 bg-cyan-950/20 p-4">
              <div className="font-mono text-[11px] uppercase text-cyan-300">
                Cost Saved vs Fixed Large
              </div>
              <div className="mt-1 font-mono text-3xl font-bold text-cyan-300">
                -{summary.cost_reduction_vs_large_pct}%
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-400">
                ${summary.adaptive_total_cost_usd.toFixed(5)} vs $
                {summary.fixed_large_total_cost_usd.toFixed(5)}
              </div>
            </div>

            <div className="rounded-2xl border border-violet-500/30 bg-violet-950/20 p-4">
              <div className="font-mono text-[11px] uppercase text-violet-300">
                Tokens Saved vs Fixed Large
              </div>
              <div className="mt-1 font-mono text-3xl font-bold text-violet-300">
                -{summary.token_reduction_vs_large_pct}%
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-400">
                {summary.adaptive_total_tokens.toLocaleString()} vs{' '}
                {summary.fixed_large_total_tokens.toLocaleString()} tok
              </div>
            </div>

            <div className="rounded-2xl border border-amber-500/30 bg-amber-950/20 p-4">
              <div className="font-mono text-[11px] uppercase text-amber-300">
                Accuracy vs Fixed Small
              </div>
              <div className="mt-1 font-mono text-3xl font-bold text-amber-300">
                {summary.adaptive_accuracy_pct}%
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-400">
                +{summary.accuracy_gain_vs_small_pct} pts over Fixed Small (
                {summary.fixed_small_accuracy_pct}%)
              </div>
            </div>
          </div>

          {/* Charts */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
              <h3 className="mb-3 font-mono text-xs font-semibold uppercase text-slate-300">
                Average Latency (ms) vs Accuracy (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={latencyChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="pipeline" stroke="#94a3b8" fontSize={11} />
                    <YAxis yAxisId="left" stroke="#38bdf8" fontSize={11} />
                    <YAxis yAxisId="right" orientation="right" domain={[0, 100]} stroke="#34d399" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0b101d',
                        borderColor: '#334155',
                        fontSize: 12,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar yAxisId="left" dataKey="Avg Latency (ms)" fill="#38bdf8" radius={[6, 6, 0, 0]} />
                    <Bar yAxisId="right" dataKey="Accuracy (%)" fill="#34d399" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
              <h3 className="mb-3 font-mono text-xs font-semibold uppercase text-slate-300">
                Total Compute Consumption (Tokens across 12 Queries)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={tokenChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="pipeline" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#a78bfa" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0b101d',
                        borderColor: '#334155',
                        fontSize: 12,
                      }}
                    />
                    <Bar dataKey="Tokens" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Per-Query Table */}
          <div className="overflow-hidden rounded-2xl border border-slate-800 bg-[#0b101d]">
            <div className="border-b border-slate-800 px-4 py-3 font-mono text-xs font-semibold uppercase text-slate-300">
              Per-Query Dynamic Routing Breakdown
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#070b15] font-mono text-[10px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5">Case</th>
                    <th className="px-4 py-2.5">Category</th>
                    <th className="px-4 py-2.5">NeuroRoute Dynamic Path</th>
                    <th className="px-4 py-2.5">Adaptive ms / Acc</th>
                    <th className="px-4 py-2.5">Small ms / Acc</th>
                    <th className="px-4 py-2.5">Large ms / Acc</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {summary.cases.map((c) => (
                    <tr key={c.case_id} className="hover:bg-slate-900/50">
                      <td className="px-4 py-2.5 font-mono text-cyan-300">{c.case_id}</td>
                      <td className="px-4 py-2.5">
                        <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                          {c.category}
                        </span>
                      </td>
                      <td className="max-w-xs px-4 py-2.5">
                        <div className="flex flex-wrap gap-1">
                          {c.adaptive_path.map((step, i) => (
                            <span
                              key={i}
                              className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                                step.startsWith('Escalated')
                                  ? 'bg-amber-500/20 text-amber-300'
                                  : 'bg-slate-800/90 text-slate-300'
                              }`}
                            >
                              {step}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="px-4 py-2.5 font-mono">
                        <span className="text-cyan-300">{c.adaptive_latency_ms.toFixed(0)}ms</span> ·{' '}
                        <span className="text-emerald-300">{(c.adaptive_score * 100).toFixed(0)}%</span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-slate-400">
                        {c.fixed_small_latency_ms.toFixed(0)}ms ·{' '}
                        <span className={c.fixed_small_score < 0.7 ? 'text-rose-400' : 'text-slate-300'}>
                          {(c.fixed_small_score * 100).toFixed(0)}%
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-slate-400">
                        {c.fixed_large_latency_ms.toFixed(0)}ms · {(c.fixed_large_score * 100).toFixed(0)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
