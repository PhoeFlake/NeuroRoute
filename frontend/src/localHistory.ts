import type { InferenceResponse } from './types';

const STORAGE_KEY = 'neuroroute_local_runs_v1';

export interface LocalRunRecord {
  run_id: string;
  timestamp: string;
  query: string;
  mode: string;
  domain: string;
  complexity_score: number;
  initial_tier: string;
  escalations: number;
  confidence: number;
  total_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  baseline_cost_usd: number;
  baseline_latency_ms: number;
  stopping_reason: string;
  execution_mode: string;
  helpful: number | null;
}

function readLocalRuns(): LocalRunRecord[] {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return [];
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as LocalRunRecord[]) : [];
  } catch {
    return [];
  }
}

function writeLocalRuns(runs: LocalRunRecord[]): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(runs.slice(0, 25)));
  } catch {
    // Ignore storage quota / privacy mode errors
  }
}

export function recordLocalRun(resp: InferenceResponse): void {
  if (resp.mode !== 'adaptive') return;
  const entry: LocalRunRecord = {
    run_id: resp.run_id,
    timestamp: resp.timestamp,
    query: resp.query,
    mode: resp.mode,
    domain: resp.complexity.domain,
    complexity_score: resp.complexity.complexity_score,
    initial_tier: resp.complexity.estimated_tier,
    escalations: resp.metrics.escalations_triggered,
    confidence: resp.confidence.score,
    total_latency_ms: resp.metrics.total_latency_ms,
    total_tokens: resp.metrics.total_tokens,
    total_cost_usd: resp.metrics.total_cost_usd,
    baseline_cost_usd: resp.metrics.baseline_large_cost_usd,
    baseline_latency_ms: resp.metrics.baseline_large_latency_ms,
    stopping_reason: resp.metrics.stopping_reason,
    execution_mode: resp.metrics.execution_mode,
    helpful: null,
  };
  const existing = readLocalRuns().filter((r) => r.run_id !== entry.run_id);
  writeLocalRuns([entry, ...existing]);
}

export function clearLocalRuns(): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function mergeTelemetryWithLocal(
  serverData: Record<string, unknown>,
  limit = 25
): Record<string, unknown> {
  const serverRuns = Array.isArray(serverData.recent_runs)
    ? (serverData.recent_runs as LocalRunRecord[])
    : [];
  const localRuns = readLocalRuns();

  const byId = new Map<string, LocalRunRecord>();
  // Insert local runs first so server records override on matching run_id
  for (const r of localRuns) {
    if (r && r.run_id) byId.set(r.run_id, r);
  }
  for (const r of serverRuns) {
    if (r && r.run_id) byId.set(r.run_id, r);
  }

  const merged = Array.from(byId.values())
    .sort((a, b) => String(b.timestamp || '').localeCompare(String(a.timestamp || '')))
    .slice(0, limit);

  if (merged.length === serverRuns.length && serverRuns.every((r, i) => r.run_id === merged[i]?.run_id)) {
    return serverData;
  }

  // Persist merged window locally so container switches preserve server-seen runs too
  writeLocalRuns(merged);

  const totalRuns = merged.length;
  const totalCost = merged.reduce((s, r) => s + Number(r.total_cost_usd || 0), 0);
  const baselineCost = merged.reduce((s, r) => s + Number(r.baseline_cost_usd || 0), 0);
  const avgLat = totalRuns
    ? merged.reduce((s, r) => s + Number(r.total_latency_ms || 0), 0) / totalRuns
    : 0;
  const baseLat = totalRuns
    ? merged.reduce((s, r) => s + Number(r.baseline_latency_ms || 0), 0) / totalRuns
    : 0;
  const totalTokens = merged.reduce((s, r) => s + Number(r.total_tokens || 0), 0);
  const avgConf = totalRuns
    ? merged.reduce((s, r) => s + Number(r.confidence || 0), 0) / totalRuns
    : 0;
  const escalatedRuns = merged.filter((r) => Number(r.escalations || 0) > 0).length;

  const tierDist: Record<string, number> = {};
  for (const r of merged) {
    const t = String(r.initial_tier || 'small');
    tierDist[t] = (tierDist[t] || 0) + 1;
  }

  const escPct = totalRuns ? Math.round((escalatedRuns / totalRuns) * 1000) / 10 : 0;
  const policy = (serverData.policy || {}) as Record<string, unknown>;

  return {
    ...serverData,
    total_adaptive_runs: totalRuns,
    avg_latency_ms: Math.round(avgLat * 10) / 10,
    avg_baseline_latency_ms: Math.round(baseLat * 10) / 10,
    latency_savings_pct:
      baseLat > 0 ? Math.round(Math.max(0, (1 - avgLat / baseLat) * 100) * 10) / 10 : 0,
    total_cost_usd: Number(totalCost.toFixed(6)),
    total_baseline_cost_usd: Number(baselineCost.toFixed(6)),
    cost_savings_pct:
      baselineCost > 0
        ? Math.round(Math.max(0, (1 - totalCost / baselineCost) * 100) * 10) / 10
        : 0,
    total_tokens: totalTokens,
    avg_confidence: Math.round(avgConf * 1000) / 1000,
    escalated_runs: escalatedRuns,
    escalation_rate_pct: escPct,
    tier_distribution: tierDist,
    recent_runs: merged,
    policy: {
      ...policy,
      total_runs_observed: totalRuns,
      escalation_rate: totalRuns ? Math.round((escalatedRuns / totalRuns) * 1000) / 1000 : 0,
    },
  };
}
