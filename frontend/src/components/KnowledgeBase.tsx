import React, { useEffect, useRef, useState } from 'react';
import { FileUp, Search, Trash2 } from 'lucide-react';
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
    setStatusMsg('DOCUMENT INDEXED INTO HYBRID VECTOR STORE.');
    await loadDocs();
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    try {
      await api.uploadRagFile(file, 'Uploaded');
      setStatusMsg(`INDEXED ${file.name.toUpperCase()} INTO VECTOR STORE.`);
      await loadDocs();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'UPLOAD FAILED');
    }
  };

  const handleDelete = async (docId: string) => {
    await api.deleteRagDocument(docId);
    await loadDocs();
  };

  return (
    <div className="space-y-7">
      {/* SECTION 01: VECTOR DB SPEC & LIVE SEMANTIC PROBE */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          01
        </div>
        <div className="flex-1 p-5 sm:p-6">
          <h2 className="font-display text-xl font-black uppercase tracking-tight text-[#F4F4F0]">
            EMBEDDING ENGINE &amp; SEMANTIC PROBE
          </h2>

          {stats && (
            <div className="mt-4 grid grid-cols-1 gap-3.5 sm:grid-cols-3">
              <div className="brutal-card-blue p-3.5">
                <span className="rounded-[3px] bg-[#3875F6] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                  VECTOR ENGINE
                </span>
                <div className="mt-2 text-xs font-semibold text-[#F4F4F0]">
                  {stats.embedding_engine}
                </div>
                <div className="mt-1 font-mono text-[10px] text-[#9A9AA6]">{stats.storage}</div>
              </div>
              <div className="brutal-card-sm p-3.5">
                <span className="rounded-[3px] bg-[#F4F4F0] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-[#09090B]">
                  INDEXED CORPUS
                </span>
                <div className="mt-2 font-display text-2xl font-black text-[#F4F4F0]">
                  {stats.document_count} DOCS · {stats.chunk_count} CHUNKS
                </div>
              </div>
              <div className="brutal-card-orange p-3.5">
                <span className="rounded-[3px] bg-[#FF5436] px-2 py-0.5 font-mono text-[10px] font-bold uppercase text-white">
                  VECTOR DIMENSIONS
                </span>
                <div className="mt-2 font-display text-2xl font-black text-[#F4F4F0]">
                  {stats.vector_dimensions.toLocaleString()}
                </div>
              </div>
            </div>
          )}

          <form onSubmit={handleSearch} className="mt-5 flex flex-wrap gap-2.5">
            <input
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="Probe the vector index with any query..."
              className="min-w-[240px] flex-1 rounded-[5px] border-[1.5px] border-[#F4F4F0]/60 bg-[#09090B] px-3.5 py-2 text-xs text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
            />
            <button
              type="submit"
              className="brutal-btn-blue flex items-center gap-1.5 bg-[#3875F6] px-4 py-2 font-mono text-xs font-bold uppercase text-white"
            >
              <Search className="h-3.5 w-3.5" />
              PROBE INDEX
            </button>
          </form>

          {searchMeta && (
            <div className="mt-2.5 font-mono text-[11px] uppercase text-[#A1A1AA]">
              TOP COSINE SIMILARITY:{' '}
              <span className="font-bold text-[#3875F6]">{searchMeta.sim.toFixed(3)}</span> · QUERY
              LATENCY: <span className="font-bold text-[#F4F4F0]">{searchMeta.ms} MS</span>
            </div>
          )}

          {searchResults.length > 0 && (
            <div className="mt-3 space-y-2">
              {searchResults.map((r, i) => (
                <div
                  key={i}
                  className="rounded-[5px] border-[1.5px] border-[#3875F6]/70 bg-[#09090B] p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[#F4F4F0]">▪ {r.title}</span>
                    <span className="rounded-[3px] bg-[#3875F6] px-2 py-0.5 font-mono text-[10px] font-bold text-white">
                      COSINE {r.similarity.toFixed(3)}
                    </span>
                  </div>
                  <p className="mt-1 text-[#A1A1AA]">{r.chunk_text}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* SECTION 02: INGESTION & DOCUMENT CORPUS */}
      <div className="brutal-card flex overflow-hidden">
        <div className="hidden sm:flex w-16 shrink-0 flex-col items-center bg-[#F4F4F0] pt-6 font-display text-2xl font-black text-[#09090B]">
          02
        </div>
        <div className="flex-1 p-5 sm:p-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lg:col-span-5">
              <div className="mb-3 flex items-center justify-between gap-2">
                <h3 className="font-display text-lg font-black uppercase text-[#F4F4F0]">
                  INGEST DOCUMENT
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
                  className="brutal-btn-white flex items-center gap-1.5 px-2.5 py-1.5 font-mono text-[10px] font-bold uppercase text-[#F4F4F0]"
                >
                  <FileUp className="h-3.5 w-3.5 text-[#3875F6]" />
                  UPLOAD PDF/TXT
                </button>
              </div>

              <form onSubmit={handleAdd} className="space-y-3">
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Document Title (e.g., Q4 Pricing Policy)"
                  className="w-full rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] px-3 py-2 text-xs text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
                />
                <input
                  value={category}
                  onChange={(e) => setCategory(e.target.value)}
                  placeholder="Category"
                  className="w-full rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] px-3 py-2 text-xs text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
                />
                <textarea
                  rows={5}
                  value={content}
                  onChange={(e) => setContent(e.target.value)}
                  placeholder="Paste domain text (min 20 chars) — auto-chunked and embedded..."
                  className="w-full rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#09090B] px-3 py-2 text-xs text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
                />
                <button
                  type="submit"
                  className="brutal-btn-blue w-full bg-[#3875F6] py-2 font-mono text-xs font-bold uppercase tracking-wider text-white"
                >
                  INDEX DOCUMENT
                </button>
                {statusMsg && (
                  <p className="font-mono text-[10.5px] font-bold text-[#3875F6]">{statusMsg}</p>
                )}
              </form>
            </div>

            <div className="lg:col-span-7">
              <h3 className="mb-3 font-display text-lg font-black uppercase text-[#F4F4F0]">
                INDEXED CORPUS ({docs.length})
              </h3>
              <div className="max-h-[420px] space-y-2.5 overflow-y-auto pr-1">
                {docs.map((d) => (
                  <div
                    key={d.doc_id}
                    className="rounded-[5px] border-[1.5px] border-[#F4F4F0]/35 bg-[#09090B] p-3.5 transition hover:border-[#F4F4F0]"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-bold text-[#F4F4F0]">▪ {d.title}</span>
                          <span className="rounded-[3px] bg-[#F4F4F0] px-1.5 py-0.5 font-mono text-[9.5px] font-bold uppercase text-[#09090B]">
                            {d.category}
                          </span>
                        </div>
                        <div className="mt-0.5 font-mono text-[10px] text-[#8E8E9B]">
                          {d.doc_id} · {d.chunk_count} CHUNKS · {d.word_count} WORDS
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => handleDelete(d.doc_id)}
                        className="rounded-[4px] border border-transparent p-1.5 text-[#8E8E9B] hover:border-[#FF5436] hover:text-[#FF5436]"
                        title="Remove document"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-[#A1A1AA]">{d.preview}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
