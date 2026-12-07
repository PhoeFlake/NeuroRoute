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
import { AlertTriangle, Check, ChevronDown, ChevronRight, Copy, Loader2 } from 'lucide-react';
import { runChunkedBenchmark } from '../api';
import type { BenchmarkSummary, ExecutionMode } from '../types';

interface Props {
  onModeObserved?: (mode: ExecutionMode) => void;
}

export const BenchmarkArena: React.FC<Props> = ({ onModeObserved }) => {
  const [suite, setSuite] = useState<'quick' | 'full'>('quick');
  const [summary, setSummary] = useState<BenchmarkSummary | null>(null);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ completed: number; total: number; query: string }>({
    completed: 0,
    total: 5,
    query: '',
  });
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleRun = async () => {
    const initialTotal = suite === 'quick' ? 5 : 12;
    setRunning(true);
    setError(null);
    setStatusNote(null);
    setShowDetails(false);
    setProgress({ completed: 0, total: initialTotal, query: 'Starting comparison...' });
    try {
      const res = await runChunkedBenchmark(
        (completed, total, currentQuery) => {
          setProgress({ completed, total, query: currentQuery });
          setStatusNote(null);
        },
        {
          suite,
          onStatus: (msg) => setStatusNote(msg || null),
        }
      );
      setSummary(res);
      onModeObserved?.(res.execution_mode);
    } catch (err) {
      let raw = err instanceof Error ? err.message : '';
      try {
        const parsed = JSON.parse(raw) as { detail?: string };
        if (parsed?.detail) raw = parsed.detail;
      } catch {
        // Not JSON
      }
      if (raw.toLowerCase().includes('rate') || raw.includes('429')) {
        setError('Groq rate limit was reached during the test. Wait a minute and try again.');
      } else if (
        progress.completed > 0 ||
        raw.toLowerCase().includes('fetch') ||
        raw.toLowerCase().includes('network')
      ) {
        setError(
          "A comparison request timed out or lost connection (often due to Vercel's serverless timeout or Groq rate limits). Wait a moment and try again."
        );
      } else {
        setError(raw || 'The comparison stopped before finishing. Please try again.');
      }
    } finally {
      setRunning(false);
      setStatusNote(null);
    }
  };

  const copySummary = () => {
    if (!summary) return;
    const text = [
      `NeuroRoute Comparison (${summary.total_cases} questions):`,
      `- Faster by ${summary.latency_reduction_vs_large_pct}% than always using the large model (${summary.adaptive_avg_latency_ms} ms vs ${summary.fixed_large_avg_latency_ms} ms)`,
      `- Cheaper by ${summary.cost_reduction_vs_large_pct}% than always using the large model ($${summary.adaptive_total_cost_usd.toFixed(5)} vs $${summary.fixed_large_total_cost_usd.toFixed(5)})`,
      `- Accuracy: ${summary.adaptive_accuracy_pct}% with Smart routing vs ${summary.fixed_small_accuracy_pct}% always using the small model`,
    ].join('\n');
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const latencyChartData = summary
    ? [
        {
          pipeline: 'Always small model',
          'Average time (ms)': summary.fixed_small_avg_latency_ms,
          'Accuracy (%)': summary.fixed_small_accuracy_pct,
        },
        {
          pipeline: 'Smart routing',
          'Average time (ms)': summary.adaptive_avg_latency_ms,
          'Accuracy (%)': summary.adaptive_accuracy_pct,
        },
        {
          pipeline: 'Always large model',
          'Average time (ms)': summary.fixed_large_avg_latency_ms,
          'Accuracy (%)': summary.fixed_large_accuracy_pct,
        },
      ]
    : [];

  const pctDone = progress.total > 0 ? Math.round((progress.completed / progress.total) * 100) : 0;

  return (
    <div className="space-y-10">
      {/* Main Action Card */}
      <section className="brutal-card p-6 sm:p-8">
        <div className="flex flex-wrap items-center justify-between gap-6">
          <div className="max-w-xl">
            <h1 className="font-display text-3xl font-black text-[#F4F4F0]">Compare</h1>
            <p className="mt-2.5 text-base leading-relaxed text-[#A1A1AA]">
              Test Smart routing against always using a small model or always using a large model on
              the same set of questions.
            </p>
            <p className="mt-2 font-mono text-xs text-[#A1A1AA]">
              {suite === 'quick'
                ? '5 questions (1 per category), ~15 seconds, low API usage.'
                : 'All 12 questions, ~45–60 seconds, higher API usage.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex overflow-hidden rounded-[5px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B]">
              <button
                type="button"
                disabled={running}
                onClick={() => setSuite('quick')}
                className={`px-3.5 py-2 font-mono text-xs font-semibold transition-colors disabled:opacity-50 ${
                  suite === 'quick'
                    ? 'bg-[#3875F6] text-white'
                    : 'text-[#A1A1AA] hover:text-[#F4F4F0]'
                }`}
              >
                Quick · 5 questions
              </button>
              <button
                type="button"
                disabled={running}
                onClick={() => setSuite('full')}
                className={`border-l border-[#F4F4F0]/30 px-3.5 py-2 font-mono text-xs font-semibold transition-colors disabled:opacity-50 ${
                  suite === 'full'
                    ? 'bg-[#3875F6] text-white'
                    : 'text-[#A1A1AA] hover:text-[#F4F4F0]'
                }`}
              >
                Full · 12 questions
              </button>
            </div>

            <button
              type="button"
              disabled={running}
              onClick={handleRun}
              className="brutal-btn-primary flex items-center gap-2.5 px-6 py-3 font-sans text-base font-bold disabled:opacity-50"
            >
              {running && <Loader2 className="h-4 w-4 animate-spin" />}
              <span>{running ? 'Running comparison...' : 'Run comparison'}</span>
            </button>
          </div>
        </div>

        {/* Live Progress Bar */}
        {running && (
          <div className="mt-6 rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-4">
            <div className="flex items-center justify-between text-sm">
              <span className="font-sans font-medium text-[#F4F4F0]">
                Testing question{' '}
                <span className="font-mono font-bold text-[#3875F6]">
                  {Math.min(progress.completed + 1, progress.total)} of {progress.total}
                </span>
              </span>
              <span className="font-mono text-xs text-[#A1A1AA]">{pctDone}%</span>
            </div>
            <div className="mt-2.5 h-3 overflow-hidden border border-[#F4F4F0]/40 bg-[#111116]">
              <div
                className="h-full bg-[#3875F6] transition-all duration-300"
                style={{ width: `${Math.max(5, pctDone)}%` }}
              />
            </div>
            {progress.query && (
              <p className="mt-2.5 truncate text-sm text-[#A1A1AA]">{progress.query}</p>
            )}
            {statusNote && (
              <p className="mt-2 font-mono text-xs text-[#FF5436]">{statusNote}</p>
            )}
          </div>
        )}

        {error && (
          <div className="mt-6 flex items-center gap-3 rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#09090B] p-4 text-base text-[#F4F4F0]">
            <AlertTriangle className="h-5 w-5 shrink-0 text-[#FF5436]" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Empty State */}
      {!summary && !running && !error && (
        <section className="rounded-[6px] border-[1.5px] border-dashed border-[#F4F4F0]/35 bg-[#111116]/70 p-8 text-center">
          <p className="text-base text-[#A1A1AA]">
            Click Run comparison above to measure how much faster and cheaper Smart routing is
            compared to fixed models.
          </p>
        </section>
      )}

      {/* 3 Big Plain-Language Results */}
      {summary && (
        <>
          <section className="space-y-4">
            <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
              <div className="brutal-card-blue p-6">
                <div className="font-mono text-xs text-[#A1A1AA]">Speed</div>
                <div className="mt-2 font-display text-4xl font-black text-[#F4F4F0]">
                  <span className="font-mono">{Math.round(summary.latency_reduction_vs_large_pct)}%</span>{' '}
                  faster
                </div>
                <p className="mt-2.5 text-base leading-relaxed text-[#D4D4D8]">
                  Smart routing answered faster on average than always using the large model.
                </p>
              </div>

              <div className="brutal-card p-6">
                <div className="font-mono text-xs text-[#A1A1AA]">Cost</div>
                <div className="mt-2 font-display text-4xl font-black text-[#F4F4F0]">
                  <span className="font-mono">{Math.round(summary.cost_reduction_vs_large_pct)}%</span>{' '}
                  cheaper
                </div>
                <p className="mt-2.5 text-base leading-relaxed text-[#D4D4D8]">
                  Smart routing spent less overall than always using the large model.
                </p>
              </div>

              <div className="brutal-card-orange p-6">
                <div className="font-mono text-xs text-[#A1A1AA]">Accuracy</div>
                <div className="mt-2 font-display text-4xl font-black text-[#F4F4F0]">
                  <span className="font-mono">{Math.round(summary.adaptive_accuracy_pct)}%</span> vs{' '}
                  <span className="font-mono">{Math.round(summary.fixed_small_accuracy_pct)}%</span>
                </div>
                <p className="mt-2.5 text-base leading-relaxed text-[#D4D4D8]">
                  Smart routing accuracy compared to always using the small model.
                </p>
              </div>
            </div>

            {summary.execution_mode !== 'live_groq' && (
              <div className="flex items-center gap-3 rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#FF5436]/15 px-4 py-3 text-base text-[#F4F4F0]">
                <AlertTriangle className="h-5 w-5 shrink-0 text-[#FF5436]" />
                <span>
                  {summary.execution_mode === 'mixed'
                    ? 'Mixed run: some calls in this comparison used simulation.'
                    : 'Demo mode comparison: results below came from the local simulator, not live Groq.'}
                </span>
              </div>
            )}

            {summary.mixed_grading && (
              <div className="flex items-center gap-3 rounded-[5px] border-[1.5px] border-[#FF5436] bg-[#FF5436]/15 px-4 py-3 text-base text-[#F4F4F0]">
                <AlertTriangle className="h-5 w-5 shrink-0 text-[#FF5436]" />
                <span>
                  Mixed grading: the judge model hit a rate limit on part of this run, so some
                  questions used the fallback rubric checker instead.
                </span>
              </div>
            )}

            <p className="text-sm text-[#A1A1AA]">
              How accuracy is judged: numeric answers use a negation-safe exact check, and open
              questions are graded against a rubric by a separate judge model
              {summary.judge_model ? ` (${summary.judge_model})` : ''} with identical Calculator
              access across all three setups.
            </p>
          </section>

          {/* Collapsed "Show details" Toggle */}
          <section className="brutal-card p-6">
            <button
              type="button"
              onClick={() => setShowDetails((v) => !v)}
              className="flex w-full items-center justify-between text-left"
            >
              <span className="flex items-center gap-2.5 font-sans text-base font-bold text-[#F4F4F0]">
                {showDetails ? (
                  <ChevronDown className="h-5 w-5 text-[#3875F6]" />
                ) : (
                  <ChevronRight className="h-5 w-5 text-[#3875F6]" />
                )}
                Show details
              </span>
              <span className="text-sm text-[#A1A1AA]">
                {showDetails ? 'Hide details' : 'Charts and question-by-question results'}
              </span>
            </button>

            {showDetails && (
              <div className="mt-6 space-y-8 border-t border-[#F4F4F0]/20 pt-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="text-sm text-[#A1A1AA]">
                    Total tokens used:{' '}
                    <span className="font-mono text-[#F4F4F0]">
                      {summary.adaptive_total_tokens.toLocaleString()}
                    </span>{' '}
                    (Smart routing) vs{' '}
                    <span className="font-mono text-[#F4F4F0]">
                      {summary.fixed_large_total_tokens.toLocaleString()}
                    </span>{' '}
                    (Always large model)
                  </div>
                  <button
                    type="button"
                    onClick={copySummary}
                    className="brutal-btn-white flex items-center gap-2 px-3.5 py-2 font-sans text-sm font-semibold text-[#F4F4F0]"
                  >
                    {copied ? (
                      <Check className="h-4 w-4 text-[#3875F6]" />
                    ) : (
                      <Copy className="h-4 w-4 text-[#3875F6]" />
                    )}
                    {copied ? 'Copied' : 'Copy summary'}
                  </button>
                </div>

                <div className="rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B] p-5">
                  <div className="mb-4 text-sm font-medium text-[#F4F4F0]">
                    Average wait time (ms) and accuracy (%) across all three approaches
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={latencyChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#23232C" />
                        <XAxis dataKey="pipeline" stroke="#A1A1AA" fontSize={12} />
                        <YAxis yAxisId="left" stroke="#3875F6" fontSize={12} />
                        <YAxis
                          yAxisId="right"
                          orientation="right"
                          domain={[0, 100]}
                          stroke="#F4F4F0"
                          fontSize={12}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#111116',
                            border: '1.5px solid #F4F4F0',
                            fontSize: 13,
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: 12 }} />
                        <Bar yAxisId="left" dataKey="Average time (ms)" fill="#3875F6" />
                        <Bar yAxisId="right" dataKey="Accuracy (%)" fill="#F4F4F0" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="overflow-x-auto rounded-[5px] border border-[#F4F4F0]/30 bg-[#09090B]">
                  <table className="w-full text-left text-sm">
                    <thead className="border-b border-[#F4F4F0]/25 bg-[#111116] font-mono text-xs text-[#A1A1AA]">
                      <tr>
                        <th className="px-4 py-3">Question</th>
                        <th className="px-4 py-3">Smart routing</th>
                        <th className="px-4 py-3">Always small</th>
                        <th className="px-4 py-3">Always large</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#F4F4F0]/15">
                      {summary.cases.map((c) => (
                        <tr key={c.case_id} className="hover:bg-[#15151C]">
                          <td className="max-w-md px-4 py-3 text-[#F4F4F0]">
                            <div className="line-clamp-2">{c.query}</div>
                            {c.adaptive_escalated && (
                              <span className="mt-1 inline-block rounded-[3px] bg-[#FF5436] px-2 py-0.5 text-xs font-medium text-white">
                                Retried with stronger model
                              </span>
                            )}
                          </td>
                          <td className="px-4 py-3 font-mono text-[#3875F6]">
                            {c.adaptive_latency_ms.toFixed(0)} ms · {(c.adaptive_score * 100).toFixed(0)}%
                          </td>
                          <td className="px-4 py-3 font-mono text-[#A1A1AA]">
                            {c.fixed_small_latency_ms.toFixed(0)} ms ·{' '}
                            {(c.fixed_small_score * 100).toFixed(0)}%
                          </td>
                          <td className="px-4 py-3 font-mono text-[#A1A1AA]">
                            {c.fixed_large_latency_ms.toFixed(0)} ms ·{' '}
                            {(c.fixed_large_score * 100).toFixed(0)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
};
