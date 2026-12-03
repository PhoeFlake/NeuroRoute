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

const API_BASE = '/api';

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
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
  getTelemetry: (limit = 30) => jsonFetch<Record<string, unknown>>(`/telemetry?limit=${limit}`),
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
    const res = await fetch(`${API_BASE}/rag/upload`, { method: 'POST', body: form });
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
  const res = await fetch(`${API_BASE}/infer/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok || !res.body) {
    throw new Error(`Streaming request failed (${res.status})`);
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
