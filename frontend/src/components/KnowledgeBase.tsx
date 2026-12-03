import React, { useEffect, useRef, useState } from 'react';
import { Database, FileUp, Plus, Search, Trash2 } from 'lucide-react';
import { api } from '../api';
import type { HealthResponse, RagDocumentSummary, RetrievedChunk } from '../types';

export const KnowledgeBase: React.FC = () => {
  const [stats, setStats] = useState<HealthResponse['rag_stats'] | null>(null);
  const [docs, setDocs] = useState<RagDocumentSummary[]>([]);
  const [searchQ, setSearchQ] = useState('Tier-1 SLA outage credit schedule');
  const [searchResults, setSearchResults] = useState<RetrievedChunk[]>([]);
  const [searchMeta, setSearchMeta] = useState<{ sim: number; ms: number } | null>(null);

  const [title, setTitle] = useState('');
  const [category, setCategory] = useState('Custom');
  const [content, setContent] = useState('');
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const loadDocs = async () => {
    const res = await api.listRagDocuments();
    setStats(res.stats);
    setDocs(res.documents);
  };

  useEffect(() => {
    loadDocs();
  }, []);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!searchQ.trim()) return;
    const res = await api.searchRag(searchQ);
    setSearchResults(res.results);
    setSearchMeta({ sim: res.top_similarity, ms: res.latency_ms });
  };

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || content.trim().length < 20) return;
    await api.addRagDocument(title, category, content);
    setTitle('');
    setContent('');
    setStatusMsg('Document indexed into hybrid vector store.');
    await loadDocs();
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    try {
      await api.uploadRagFile(file, 'Uploaded');
      setStatusMsg(`Indexed ${file.name} into vector store.`);
      await loadDocs();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Upload failed');
    }
  };

  const handleDelete = async (docId: string) => {
    await api.deleteRagDocument(docId);
    await loadDocs();
  };

  return (
    <div className="space-y-5">
      {/* Vector DB Architecture Summary */}
      {stats && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3.5 sm:col-span-2">
            <div className="font-mono text-[10px] uppercase text-teal-400">Embedding &amp; Index</div>
            <div className="mt-1 text-xs font-medium text-slate-200">{stats.embedding_engine}</div>
            <div className="mt-0.5 font-mono text-[11px] text-slate-500">{stats.storage}</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3.5">
            <div className="font-mono text-[10px] uppercase text-slate-400">Indexed Corpus</div>
            <div className="mt-1 font-mono text-xl font-bold text-slate-100">
              {stats.document_count} docs · {stats.chunk_count} chunks
            </div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#0b101d] p-3.5">
            <div className="font-mono text-[10px] uppercase text-slate-400">Vector Dimensions</div>
            <div className="mt-1 font-mono text-xl font-bold text-cyan-300">
              {stats.vector_dimensions.toLocaleString()}
            </div>
          </div>
        </div>
      )}

      {/* Semantic Probe Playground */}
      <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4">
        <h3 className="mb-2.5 flex items-center gap-2 font-mono text-xs font-semibold uppercase text-teal-300">
          <Search className="h-4 w-4" />
          Live Semantic Retrieval Probe (What the Complexity Estimator sees)
        </h3>
        <form onSubmit={handleSearch} className="flex gap-2">
          <input
            value={searchQ}
            onChange={(e) => setSearchQ(e.target.value)}
            placeholder="Test any query against the vector index..."
            className="flex-1 rounded-xl border border-slate-800 bg-[#070b15] px-3.5 py-2 text-xs text-slate-100 focus:border-teal-500/60 focus:outline-none"
          />
          <button
            type="submit"
            className="rounded-xl bg-teal-500/20 px-4 py-2 text-xs font-semibold text-teal-300 ring-1 ring-teal-500/40 hover:bg-teal-500/30"
          >
            Probe Index
          </button>
        </form>
        {searchMeta && (
          <div className="mt-2 font-mono text-[11px] text-slate-400">
            Top cosine similarity: <span className="text-teal-300">{searchMeta.sim.toFixed(3)}</span>{' '}
            · Query latency: <span className="text-cyan-300">{searchMeta.ms} ms</span>
          </div>
        )}
        {searchResults.length > 0 && (
          <div className="mt-3 space-y-2">
            {searchResults.map((r, i) => (
              <div
                key={i}
                className="rounded-xl border border-slate-800 bg-[#070b15] p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-200">{r.title}</span>
                  <span className="rounded bg-teal-500/15 px-2 py-0.5 font-mono text-[10px] text-teal-300">
                    cosine {r.similarity.toFixed(3)}
                  </span>
                </div>
                <p className="mt-1 text-slate-400">{r.chunk_text}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Add Document + Document List */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4 lg:col-span-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-100">
              <Plus className="h-4 w-4 text-cyan-400" />
              Ingest Knowledge Document
            </h3>
            <input
              ref={fileRef}
              type="file"
              accept=".txt,.md,.pdf"
              className="hidden"
              onChange={(e) => handleUpload(e.target.files?.[0])}
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50"
            >
              <FileUp className="h-3.5 w-3.5 text-cyan-400" />
              Upload PDF/TXT
            </button>
          </div>

          <form onSubmit={handleAdd} className="space-y-3">
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Document Title (e.g., Q4 Pricing Policy)"
              className="w-full rounded-xl border border-slate-800 bg-[#070b15] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
            />
            <input
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              placeholder="Category"
              className="w-full rounded-xl border border-slate-800 bg-[#070b15] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
            />
            <textarea
              rows={5}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Paste domain knowledge (min 20 characters) — NeuroRoute automatically chunks, embeds, and indexes it..."
              className="w-full rounded-xl border border-slate-800 bg-[#070b15] px-3 py-2 text-xs text-slate-100 focus:border-cyan-500/60 focus:outline-none"
            />
            <button
              type="submit"
              className="w-full rounded-xl bg-cyan-500/20 py-2 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-500/40 hover:bg-cyan-500/30"
            >
              Index Document
            </button>
            {statusMsg && <p className="font-mono text-[11px] text-emerald-400">{statusMsg}</p>}
          </form>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-[#0b101d] p-4 lg:col-span-7">
          <h3 className="mb-3 flex items-center gap-1.5 text-sm font-semibold text-slate-100">
            <Database className="h-4 w-4 text-teal-400" />
            Indexed Knowledge Base ({docs.length})
          </h3>
          <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1">
            {docs.map((d) => (
              <div
                key={d.doc_id}
                className="rounded-xl border border-slate-800 bg-[#070b15] p-3 transition hover:border-slate-700"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-slate-100">{d.title}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-teal-300">
                        {d.category}
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                      {d.doc_id} · {d.chunk_count} chunks · {d.word_count} words
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleDelete(d.doc_id)}
                    className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-500/10 hover:text-rose-400"
                    title="Remove document"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">{d.preview}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
