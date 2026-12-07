import type {
  BenchmarkCaseResult,
  BenchmarkSummary,
  ExecutionMode,
  HealthResponse,
  InferenceRequest,
  InferenceResponse,
  PolicyState,
  PresetItem,
  RagDocumentSummary,
  RetrievedChunk,
} from './types';

const rawApiUrl = (import.meta.env.VITE_API_URL || '').trim().replace(/\/+$/, '');
const API_URL = rawApiUrl
  ? rawApiUrl.endsWith('/api')
    ? rawApiUrl
    : `${rawApiUrl}/api`
  : '/api';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${url}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => jsonFetch<HealthResponse>('/health'),
  getPresets: () => jsonFetch<{ presets: PresetItem[] }>('/presets'),
  updateSettings: (groq_api_key: string, force_simulation: boolean) =>
    jsonFetch<{
      status: string;
      execution_mode: 'live_groq' | 'simulation';
      has_groq_key: boolean;
      force_simulation: boolean;
      verified_live_models_count: number;
    }>('/settings', {
      method: 'POST',
      body: JSON.stringify({ groq_api_key, force_simulation }),
    }),
  testConnection: (groq_api_key: string) =>
    jsonFetch<{
      ok: boolean;
      latency_ms: number;
      model_count: number;
      message: string;
    }>('/settings/test', {
      method: 'POST',
      body: JSON.stringify({ groq_api_key, force_simulation: false }),
    }),
  infer: (req: InferenceRequest) =>
    jsonFetch<InferenceResponse>('/infer', {
      method: 'POST',
      body: JSON.stringify(req),
    }),
  submitFeedback: (run_id: string, helpful: boolean, comment?: string) =>
    jsonFetch<PolicyState>('/feedback', {
      method: 'POST',
      body: JSON.stringify({ run_id, helpful, comment }),
    }),
  getTelemetry: (limit = 25) => jsonFetch<Record<string, unknown>>(`/telemetry?limit=${limit}`),
  clearTelemetryHistory: () =>
    jsonFetch<Record<string, unknown>>('/telemetry/history', { method: 'DELETE' }),
  optimizePolicy: () => jsonFetch<PolicyState>('/policy/optimize', { method: 'POST' }),
  resetPolicy: () => jsonFetch<PolicyState>('/policy/reset', { method: 'POST' }),
  listRagDocuments: () =>
    jsonFetch<{ stats: HealthResponse['rag_stats']; documents: RagDocumentSummary[] }>(
      '/rag/documents'
    ),
  addRagDocument: (title: string, category: string, content: string) =>
    jsonFetch('/rag/documents', {
      method: 'POST',
      body: JSON.stringify({ title, category, content }),
    }),
  uploadRagFile: async (file: File, category: string) => {
    const form = new FormData();
    form.append('file', file);
    form.append('category', category);
    const res = await fetch(`${API_URL}/rag/upload`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  },
  deleteRagDocument: (docId: string) =>
    jsonFetch(`/rag/documents/${docId}`, { method: 'DELETE' }),
  searchRag: (q: string) =>
    jsonFetch<{ query: string; top_similarity: number; latency_ms: number; results: RetrievedChunk[] }>(
      `/rag/search?q=${encodeURIComponent(q)}`
    ),
  runBenchmark: () => jsonFetch<BenchmarkSummary>('/benchmark/run', { method: 'POST' }),
  getBenchmarkDataset: () =>
    jsonFetch<{
      count: number;
      quick_indices?: number[];
      cases: Array<{ case_id: string; category: string; query: string }>;
    }>('/benchmark/dataset'),
  runBenchmarkCase: (caseIndex: number) =>
    jsonFetch<{
      case_index: number;
      total_cases: number;
      case: BenchmarkCaseResult;
      observed_modes: ExecutionMode[];
      graders_used: string[];
      judge_cost_usd: number;
      judge_model: string | null;
    }>(`/benchmark/case/${caseIndex}`, { method: 'POST' }),
  runBenchmarkCaseMode: (caseIndex: number, mode: 'adaptive' | 'fixed_small' | 'fixed_large') =>
    jsonFetch<{
      case_index: number;
      total_cases: number;
      case_id: string;
      category: string;
      query: string;
      mode: 'adaptive' | 'fixed_small' | 'fixed_large';
      latency_ms: number;
      cost_usd: number;
      tokens: number;
      score: number;
      path: string[];
      escalated: boolean;
      execution_mode: ExecutionMode;
      grader: string;
      judge_cost_usd: number;
      judge_model: string | null;
    }>(`/benchmark/case/${caseIndex}/mode/${mode}`, { method: 'POST' }),
  calibrateBenchmark: (payload: {
    avg_large_cost_usd: number;
    avg_large_latency_ms: number;
    avg_large_tokens: number;
    execution_mode: ExecutionMode;
  }) =>
    jsonFetch<{ status: string }>('/benchmark/calibrate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};

export async function streamInference(
  req: InferenceRequest,
  onEvent: (event: Record<string, unknown>) => void
): Promise<InferenceResponse | null> {
  const res = await fetch(`${API_URL}/infer/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok || !res.body) {
    throw new Error('Could not reach NeuroRoute to answer your question.');
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalResponse: InferenceResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith('data:')) continue;
      const raw = line.slice(5).trim();
      if (!raw) continue;
      try {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        onEvent(parsed);
        if (parsed.type === 'completed' && parsed.response) {
          finalResponse = parsed.response as InferenceResponse;
        }
      } catch {
        // Ignore partial chunk
      }
    }
  }
  return finalResponse;
}

export async function streamBenchmark(
  onProgress: (completed: number, total: number, currentQuery: string) => void
): Promise<BenchmarkSummary> {
  const res = await fetch(`${API_URL}/benchmark/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
  });
  if (!res.ok || !res.body) {
    throw new Error('Could not start the comparison. Check that the backend server is running.');
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let summary: BenchmarkSummary | null = null;
  let streamError: string | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith('data:')) continue;
      const raw = line.slice(5).trim();
      if (!raw) continue;
      try {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        if (parsed.type === 'progress') {
          onProgress(
            Number(parsed.completed || 0),
            Number(parsed.total || 12),
            String(parsed.current_query || '')
          );
        } else if (parsed.type === 'completed' && parsed.summary) {
          summary = parsed.summary as BenchmarkSummary;
        } else if (parsed.type === 'error') {
          streamError = String(parsed.message || 'The comparison stopped unexpectedly.');
        }
      } catch {
        // Ignore partial chunk
      }
    }
  }

  if (streamError) {
    throw new Error(streamError);
  }
  if (!summary) {
    throw new Error('The comparison did not finish. Please try again in a moment.');
  }
  return summary;
}

function aggregateExecutionModes(modes: ExecutionMode[]): ExecutionMode {
  const unique = new Set(modes);
  if (unique.has('mixed') || (unique.has('live_groq') && unique.has('simulation'))) {
    return 'mixed';
  }
  if (unique.has('live_groq')) {
    return 'live_groq';
  }
  return 'simulation';
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function callModeWithRetry(
  caseIndex: number,
  mode: 'adaptive' | 'fixed_small' | 'fixed_large',
  onStatus?: (msg: string) => void
) {
  const rateCooldownsMs = [15000, 25000];
  let rateRetries = 0;
  let transientRetries = 0;

  while (true) {
    try {
      const res = await api.runBenchmarkCaseMode(caseIndex, mode);
      onStatus?.('');
      return res;
    } catch (err) {
      const msg = err instanceof Error ? err.message.toLowerCase() : '';
      const isRateLimit = msg.includes('429') || msg.includes('rate');
      if (isRateLimit) {
        if (rateRetries >= rateCooldownsMs.length) {
          throw err;
        }
        const delayMs = rateCooldownsMs[rateRetries];
        rateRetries += 1;
        onStatus?.(
          `Groq rate limit reached — pausing ${Math.round(delayMs / 1000)}s to cool down before retrying...`
        );
        await sleepMs(delayMs);
        continue;
      }

      const isTransient =
        msg.includes('fetch') ||
        msg.includes('network') ||
        msg.includes('timeout') ||
        msg.includes('504') ||
        msg.includes('502') ||
        msg.includes('503');
      if (!isTransient || transientRetries >= 1) {
        throw err;
      }
      transientRetries += 1;
      onStatus?.('Temporary connection issue — retrying in 2s...');
      await sleepMs(2000);
    }
  }
}

export async function runChunkedBenchmark(
  onProgress: (completed: number, total: number, currentQuery: string) => void,
  options?: { suite?: 'quick' | 'full'; onStatus?: (msg: string) => void }
): Promise<BenchmarkSummary> {
  const dataset = await api.getBenchmarkDataset();
  const casesMeta = dataset.cases || [];
  if (casesMeta.length === 0) {
    throw new Error('No benchmark questions are configured on the backend.');
  }

  const suite = options?.suite ?? 'quick';
  const rawIndices =
    suite === 'quick'
      ? dataset.quick_indices && dataset.quick_indices.length > 0
        ? dataset.quick_indices
        : [0, 3, 6, 9, 11]
      : casesMeta.map((_, idx) => idx);
  const indices = rawIndices.filter((idx) => idx >= 0 && idx < casesMeta.length);
  const total = indices.length;
  if (total === 0) {
    throw new Error('No benchmark questions match the selected suite.');
  }

  const results: BenchmarkCaseResult[] = [];
  const observedModes: ExecutionMode[] = [];
  const gradersUsed = new Set<string>();
  let judgeTotalCost = 0;
  let judgeModel: string | null = null;
  let isLive = false;
  const paceDelay = () => sleepMs(isLive ? 600 : 120);

  for (let stepIdx = 0; stepIdx < total; stepIdx += 1) {
    const caseIndex = indices[stepIdx];
    const query = casesMeta[caseIndex]?.query || '';
    onProgress(stepIdx, total, query);

    const adapt = await callModeWithRetry(caseIndex, 'adaptive', options?.onStatus);
    if (adapt.execution_mode === 'live_groq') isLive = true;
    await paceDelay();

    const small = await callModeWithRetry(caseIndex, 'fixed_small', options?.onStatus);
    if (small.execution_mode === 'live_groq') isLive = true;
    await paceDelay();

    const large = await callModeWithRetry(caseIndex, 'fixed_large', options?.onStatus);
    if (large.execution_mode === 'live_groq') isLive = true;

    results.push({
      case_id: adapt.case_id,
      category: adapt.category,
      query: adapt.query,
      adaptive_latency_ms: adapt.latency_ms,
      adaptive_cost_usd: adapt.cost_usd,
      adaptive_tokens: adapt.tokens,
      adaptive_score: adapt.score,
      adaptive_path: adapt.path,
      adaptive_escalated: adapt.escalated,
      fixed_small_latency_ms: small.latency_ms,
      fixed_small_cost_usd: small.cost_usd,
      fixed_small_tokens: small.tokens,
      fixed_small_score: small.score,
      fixed_large_latency_ms: large.latency_ms,
      fixed_large_cost_usd: large.cost_usd,
      fixed_large_tokens: large.tokens,
      fixed_large_score: large.score,
    });
    observedModes.push(adapt.execution_mode, small.execution_mode, large.execution_mode);
    gradersUsed.add(adapt.grader);
    gradersUsed.add(small.grader);
    gradersUsed.add(large.grader);
    judgeTotalCost +=
      Number(adapt.judge_cost_usd || 0) +
      Number(small.judge_cost_usd || 0) +
      Number(large.judge_cost_usd || 0);
    if (adapt.judge_model || small.judge_model || large.judge_model) {
      judgeModel = adapt.judge_model || small.judge_model || large.judge_model;
    }

    onProgress(stepIdx + 1, total, query);
    if (stepIdx < total - 1) {
      await paceDelay();
    }
  }

  const n = results.length;
  const round1 = (x: number) => Math.round(x * 10) / 10;
  const round6 = (x: number) => Math.round(x * 1_000_000) / 1_000_000;

  const adaptAvgLat = round1(results.reduce((s, r) => s + r.adaptive_latency_ms, 0) / n);
  const smallAvgLat = round1(results.reduce((s, r) => s + r.fixed_small_latency_ms, 0) / n);
  const largeAvgLat = round1(results.reduce((s, r) => s + r.fixed_large_latency_ms, 0) / n);

  const adaptCost = round6(results.reduce((s, r) => s + r.adaptive_cost_usd, 0));
  const smallCost = round6(results.reduce((s, r) => s + r.fixed_small_cost_usd, 0));
  const largeCost = round6(results.reduce((s, r) => s + r.fixed_large_cost_usd, 0));

  const adaptTok = results.reduce((s, r) => s + r.adaptive_tokens, 0);
  const smallTok = results.reduce((s, r) => s + r.fixed_small_tokens, 0);
  const largeTok = results.reduce((s, r) => s + r.fixed_large_tokens, 0);

  const adaptAcc = round1((results.reduce((s, r) => s + r.adaptive_score, 0) / n) * 100);
  const smallAcc = round1((results.reduce((s, r) => s + r.fixed_small_score, 0) / n) * 100);
  const largeAcc = round1((results.reduce((s, r) => s + r.fixed_large_score, 0) / n) * 100);

  const latRed = largeAvgLat > 0 ? round1(Math.max(0, (1 - adaptAvgLat / largeAvgLat) * 100)) : 0;
  const costRed = largeCost > 0 ? round1(Math.max(0, (1 - adaptCost / largeCost) * 100)) : 0;
  const tokRed = largeTok > 0 ? round1(Math.max(0, (1 - adaptTok / largeTok) * 100)) : 0;
  const accGain = round1(adaptAcc - smallAcc);
  const escRate = round1((results.filter((r) => r.adaptive_escalated).length / n) * 100);

  const aggMode = aggregateExecutionModes(observedModes);
  const isMixedGrading = gradersUsed.has('llm_judge') && gradersUsed.has('fallback_rubric');
  let gradingMethod = 'negation_safe_numeric_rubric (demo mode)';
  if (isMixedGrading) {
    gradingMethod = 'mixed grading (LLM judge + fallback rubric on rate limit)';
  } else if (gradersUsed.has('llm_judge')) {
    gradingMethod = 'llm_judge_rubric + negation_safe_numeric';
  } else if (gradersUsed.has('fallback_rubric')) {
    gradingMethod = 'fallback_rubric (judge unavailable) + negation_safe_numeric';
  }

  try {
    await api.calibrateBenchmark({
      avg_large_cost_usd: largeCost / n,
      avg_large_latency_ms: largeAvgLat,
      avg_large_tokens: Math.round(largeTok / n),
      execution_mode: aggMode,
    });
  } catch {
    // Non-fatal: keep the finished comparison results even if calibration call hits a cold instance
  }

  return {
    benchmark_id: `bench-${Date.now().toString(16)}`,
    timestamp: new Date().toISOString(),
    execution_mode: aggMode,
    grading_method: gradingMethod,
    mixed_grading: isMixedGrading,
    judge_model: gradersUsed.has('llm_judge') ? judgeModel : null,
    judge_total_cost_usd: round6(judgeTotalCost),
    total_cases: n,
    adaptive_avg_latency_ms: adaptAvgLat,
    fixed_small_avg_latency_ms: smallAvgLat,
    fixed_large_avg_latency_ms: largeAvgLat,
    adaptive_total_cost_usd: adaptCost,
    fixed_small_total_cost_usd: smallCost,
    fixed_large_total_cost_usd: largeCost,
    adaptive_total_tokens: adaptTok,
    fixed_small_total_tokens: smallTok,
    fixed_large_total_tokens: largeTok,
    adaptive_accuracy_pct: adaptAcc,
    fixed_small_accuracy_pct: smallAcc,
    fixed_large_accuracy_pct: largeAcc,
    latency_reduction_vs_large_pct: latRed,
    cost_reduction_vs_large_pct: costRed,
    token_reduction_vs_large_pct: tokRed,
    accuracy_gain_vs_small_pct: accGain,
    escalation_rate_pct: escRate,
    cases: results,
  };
}
