import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, FileUp, Plus, Search, Trash2, X } from 'lucide-react';
import { api } from '../api';
import { isSampleDocument } from '../plainLanguage';
import type { HealthResponse, RagDocumentSummary, RetrievedChunk } from '../types';

function matchLabel(sim: number): string {
  if (sim >= 0.35) return 'Strong match';
  if (sim >= 0.18) return 'Good match';
  return 'Partial match';
}

export const KnowledgeBase: React.FC = () => {
  const [stats, setStats] = useState<HealthResponse['rag_stats'] | null>(null);
  const [docs, setDocs] = useState<RagDocumentSummary[]>([]);
  const [searchQ, setSearchQ] = useState('');
  const [hasSearched, setHasSearched] = useState(false);
  const [searchResults, setSearchResults] = useState<RetrievedChunk[]>([]);
  const [searchMeta, setSearchMeta] = useState<{ sim: number; ms: number } | null>(null);

  const [showAddForm, setShowAddForm] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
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
    setHasSearched(true);
    setSearchResults(res.results);
    setSearchMeta({ sim: res.top_similarity, ms: res.latency_ms });
  };

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || content.trim().length < 20) return;
    await api.addRagDocument(title, category, content);
    setTitle('');
    setContent('');
    setShowAddForm(false);
    setStatusMsg('Document added. NeuroRoute can now look it up when answering questions.');
    await loadDocs();
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    try {
      await api.uploadRagFile(file, 'Uploaded');
      setShowAddForm(false);
      setStatusMsg(`Added ${file.name}. NeuroRoute can now search it.`);
      await loadDocs();
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Upload failed.');
    }
  };

  const handleDelete = async (docId: string) => {
    await api.deleteRagDocument(docId);
    await loadDocs();
  };

  return (
    <div className="space-y-10">
      <section className="brutal-card p-6 sm:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-xl">
            <h1 className="font-display text-3xl font-black text-[#F4F4F0]">Documents</h1>
            <p className="mt-2.5 text-base leading-relaxed text-[#A1A1AA]">
              NeuroRoute looks up answers in these documents whenever a question needs your own
              information. Built-in entries are clearly marked as sample data.
            </p>
          </div>

          <button
            type="button"
            onClick={() => setShowAddForm((v) => !v)}
            className="brutal-btn-primary flex items-center gap-2 px-5 py-2.5 font-sans text-sm font-bold"
          >
            {showAddForm ? <X className="h-4 w-4" /> : <Plus className="h-4 w-4" />}
            <span>{showAddForm ? 'Close form' : 'Add document'}</span>
          </button>
        </div>

        {showAddForm && (
          <div className="mt-6 rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-lg font-bold text-[#F4F4F0]">Add a new document</h2>
              <div>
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
                  className="brutal-btn-white flex items-center gap-2 px-3.5 py-1.5 font-sans text-sm font-medium text-[#F4F4F0]"
                >
                  <FileUp className="h-4 w-4 text-[#3875F6]" />
                  Upload PDF or text file
                </button>
              </div>
            </div>

            <form onSubmit={handleAdd} className="space-y-3.5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Document title"
                  className="rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#111116] px-3.5 py-2.5 text-base text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
                />
                <input
                  value={category}
                  onChange={(e) => setCategory(e.target.value)}
                  placeholder="Category (e.g., Policy, Finance)"
                  className="rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#111116] px-3.5 py-2.5 text-base text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
                />
              </div>
              <textarea
                rows={4}
                value={content}
                onChange={(e) => setContent(e.target.value)}
                placeholder="Paste the document text here..."
                className="w-full rounded-[4px] border-[1.5px] border-[#F4F4F0]/50 bg-[#111116] px-3.5 py-2.5 text-base text-[#F4F4F0] focus:border-[#3875F6] focus:outline-none"
              />
              <button
                type="submit"
                className="brutal-btn-primary px-5 py-2.5 font-sans text-sm font-bold"
              >
                Save document
              </button>
            </form>
          </div>
        )}

        {statusMsg && (
          <div className="mt-4 rounded-[5px] border border-[#3875F6] bg-[#09090B] px-4 py-3 text-base text-[#F4F4F0]">
            {statusMsg}
          </div>
        )}

        <form onSubmit={handleSearch} className="mt-7">
          <label
            htmlFor="test-doc-search"
            className="block font-mono text-xs font-semibold text-[#A1A1AA]"
          >
            Test a search
          </label>
          <div className="mt-2 flex flex-wrap gap-3">
            <input
              id="test-doc-search"
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="Try searching for outage credit, warfarin, or Q3 revenue..."
              className="min-w-[240px] flex-1 rounded-[5px] border-[1.5px] border-[#F4F4F0]/60 bg-[#09090B] px-4 py-2.5 text-base text-[#F4F4F0] placeholder-[#71717A] focus:border-[#3875F6] focus:outline-none"
            />
            <button
              type="submit"
              className="brutal-btn-white flex items-center gap-2 px-5 py-2.5 font-sans text-sm font-semibold text-[#F4F4F0]"
            >
              <Search className="h-4 w-4 text-[#3875F6]" />
              Search
            </button>
          </div>
        </form>

        {!hasSearched ? (
          <p className="mt-3 text-base text-[#8E8E9B]">
            Type a topic into Test a search to see which document passages NeuroRoute would use.
          </p>
        ) : searchResults.length === 0 ? (
          <p className="mt-4 text-base text-[#A1A1AA]">
            No matching passages found. Try a broader keyword or add a new document.
          </p>
        ) : (
          <div className="mt-5 space-y-3">
            {searchResults.map((r, i) => (
              <div
                key={i}
                className="rounded-[5px] border-[1.5px] border-[#3875F6] bg-[#09090B] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-[#F4F4F0]">{r.title}</span>
                  <span className="rounded-[3px] bg-[#3875F6] px-2.5 py-0.5 font-mono text-xs text-white">
                    {matchLabel(r.similarity)}
                  </span>
                </div>
                <p className="mt-2 text-base text-[#A1A1AA]">{r.chunk_text}</p>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="brutal-card p-6 sm:p-8">
        <h2 className="font-display text-2xl font-black text-[#F4F4F0]">Your documents</h2>

        {docs.length === 0 ? (
          <p className="mt-4 text-base text-[#A1A1AA]">
            No documents yet. Click Add document above to upload or paste information you want
            NeuroRoute to search.
          </p>
        ) : (
          <div className="mt-5 space-y-4">
            {docs.map((d) => {
              const sample = isSampleDocument(d.doc_id);
              return (
                <div
                  key={d.doc_id}
                  className="rounded-[5px] border-[1.5px] border-[#F4F4F0]/35 bg-[#09090B] p-4 transition hover:border-[#F4F4F0]"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-base font-bold text-[#F4F4F0]">{d.title}</span>
                      <span className="rounded-[3px] bg-[#F4F4F0] px-2 py-0.5 font-mono text-xs font-semibold text-[#09090B]">
                        {d.category}
                      </span>
                      {sample && (
                        <span className="rounded-[3px] border border-[#FF5436] bg-[#FF5436]/15 px-2 py-0.5 font-mono text-xs font-semibold text-[#FF5436]">
                          Sample data
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDelete(d.doc_id)}
                      aria-label={`Remove ${d.title}`}
                      className="rounded-[4px] border border-transparent p-1.5 text-[#8E8E9B] hover:border-[#FF5436] hover:text-[#FF5436]"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                  <p className="mt-2 text-base leading-relaxed text-[#A1A1AA]">{d.preview}</p>
                </div>
              );
            })}
          </div>
        )}
      </section>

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
            {showAdvanced ? 'Hide technical details' : 'Search engine technical details'}
          </span>
        </button>

        {showAdvanced && stats && (
          <div className="mt-5 grid grid-cols-1 gap-4 border-t border-[#F4F4F0]/20 pt-5 sm:grid-cols-3 text-sm">
            <div className="rounded-[5px] border border-[#F4F4F0]/25 bg-[#09090B] p-4">
              <div className="font-mono text-xs text-[#8E8E9B]">Search engine</div>
              <div className="mt-1.5 text-[#F4F4F0]">{stats.embedding_engine}</div>
              <div className="mt-1 text-xs text-[#8E8E9B]">{stats.storage}</div>
            </div>
            <div className="rounded-[5px] border border-[#F4F4F0]/25 bg-[#09090B] p-4">
              <div className="font-mono text-xs text-[#8E8E9B]">Indexed size</div>
              <div className="mt-1.5 font-mono text-lg font-bold text-[#F4F4F0]">
                {stats.document_count} documents · {stats.chunk_count} passages
              </div>
            </div>
            <div className="rounded-[5px] border border-[#F4F4F0]/25 bg-[#09090B] p-4">
              <div className="font-mono text-xs text-[#8E8E9B]">Vector dimensions</div>
              <div className="mt-1.5 font-mono text-lg font-bold text-[#3875F6]">
                {stats.vector_dimensions.toLocaleString()}
              </div>
              {searchMeta && (
                <div className="mt-1 font-mono text-xs text-[#A1A1AA]">
                  Last similarity score: {searchMeta.sim.toFixed(3)} ({searchMeta.ms} ms)
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
