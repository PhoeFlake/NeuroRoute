import type {
  BenchmarkSummary,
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
