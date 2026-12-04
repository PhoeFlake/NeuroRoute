"""Local hybrid vector store (word + char-ngram TF-IDF cosine) with pre-seeded enterprise & clinical docs."""

from __future__ import annotations

import hashlib
import io
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import settings
from .schemas import RetrievedChunk


@dataclass
class KnowledgeDoc:
    doc_id: str
    title: str
    category: str
    content: str
    chunks: List[str]


SEED_DOCUMENTS: List[Dict[str, str]] = [
    {
        "doc_id": "doc-sla-01",
        "title": "Enterprise Cloud SLA & Outage Credit Policy (2026)",
        "category": "Enterprise Policy",
        "content": (
            "SpectoCloud Enterprise SLA guarantees 99.95% monthly uptime for Tier-1 production "
            "inference workloads and 99.90% for Tier-2 staging clusters. "
            "Service Credit Schedule for Tier-1 outages: If monthly uptime falls between 99.95% and 99.00%, "
            "the customer receives a 10% service credit on the monthly invoice. "
            "If monthly uptime falls between 99.00% and 95.00%, the customer receives a 25% service credit. "
            "If monthly uptime drops below 95.00%, the customer receives a 50% service credit capped at $100,000. "
            "Critical Severity-1 incidents require initial response within 15 minutes and root-cause analysis (RCA) "
            "within 48 business hours. Customers must submit credit claims within 30 calendar days of incident closure."
        ),
    },
    {
        "doc_id": "doc-clin-02",
        "title": "Clinical Pharmacology Triage: Anticoagulants & Renal Guardrails",
        "category": "Clinical Safety",
        "content": (
            "Warfarin + NSAID (Ibuprofen, Naproxen, Ketorolac) Co-Administration Protocol: "
            "Concurrent use of Warfarin with systemic NSAIDs is classified as a MAJOR / CONTRAINDICATED "
            "drug-drug interaction due to dual hemorrhagic risk: COX-1 platelet inhibition, gastric mucosal erosion, "
            "and CYP2C9 metabolic interference raising INR unpredictably. "
            "In patients with Chronic Kidney Disease (CKD) Stage 3 (eGFR 30-59 mL/min/1.73m2), systemic NSAIDs "
            "further impair prostaglandin-mediated afferent arteriolar vasodilation, risking acute kidney injury (AKI) "
            "and hyperkalemia. Mandatory clinical escalation: alert prescribing physician and pharmacist immediately, "
            "check baseline INR and serum creatinine, and evaluate low-dose acetaminophen (<= 2g/day) or non-pharmacologic "
            "alternatives under physician supervision."
        ),
    },
    {
        "doc_id": "doc-fin-03",
        "title": "FY2026 Q3 SaaS Financial Performance & Unit Economics Report",
        "category": "Finance",
        "content": (
            "NeuroRoute Cloud Q3 FY2026 Financial Summary: Total ARR reached $18.4 million, representing 64% YoY growth. "
            "Gross margin improved from 68.2% to 79.4% after migrating from fixed monolithic LLM routing to adaptive "
            "multi-tier inference routing, cutting average inference COGS per 1,000 requests from $4.80 to $1.42 (70.4% savings). "
            "Net Dollar Retention (NDR) stands at 124%, customer acquisition payback period is 11.2 months, "
            "and enterprise median contract value (ACV) is $92,000. Operating cash burn decreased by 38% QoQ."
        ),
    },
    {
        "doc_id": "doc-arch-04",
        "title": "NeuroRoute Inference Architecture & Escalation Specification",
        "category": "Engineering",
        "content": (
            "NeuroRoute replaces static Input -> Large Model -> Output pipelines with a 6-stage self-optimizing DAG: "
            "1) Sub-10ms Complexity & Modality Estimator; 2) Dynamic Model/Tool Graph Generation; "
            "3) Parallel Execution across Groq LPU tiers (Llama 3.1 8B Instant, Llama 3.3 70B Versatile, GPT-OSS 120B, "
            "Llama 4 Scout Vision, Whisper V3 Turbo) plus local Hybrid Vector RAG and Sandboxed Python Tools; "
            "4) Multi-signal Confidence Estimation checking uncertainty cues, citation grounding, and arithmetic consistency; "
            "5) Automatic Live Escalation when confidence < threshold within remaining cost/latency budgets; "
            "6) Online Policy Self-Optimizer that tunes complexity thresholds from telemetry and user feedback."
        ),
    },
    {
        "doc_id": "doc-sec-05",
        "title": "Zero-Trust AI Security & PII Governance Handbook",
        "category": "Security",
        "content": (
            "All production AI gateways must enforce strict data governance before external LLM invocation: "
            "PII redaction for SSNs, credit cards, and patient MRNs; per-request token and USD cost budgets to prevent "
            "denial-of-wallet attacks; sandboxed AST-only execution for mathematical and code tools (no OS shell or "
            "network access); and mandatory cross-model verification for high-risk clinical, legal, or financial advisories. "
            "Audit logs must retain run_id, routing path, token breakdown, confidence score, and escalation events for 90 days."
        ),
    },
    {
        "doc_id": "doc-ml-06",
        "title": "LLM Inference Optimization & Quantization Engineering Notes",
        "category": "ML Engineering",
        "content": (
            "Latency and throughput benchmarks across inference tiers: Small 8B models on Groq LPUs achieve ~560 tokens/sec "
            "with ~120ms end-to-end latency for short queries at $0.05/1M input tokens. "
            "70B versatile models deliver ~280 tokens/sec (~500-700ms with RAG) at $0.59/1M input tokens. "
            "120B reasoning models paired with cross-model verification average 1.5s-2.5s end-to-end. "
            "Routing 55-65% of routine traffic to small models while escalating ambiguous or high-risk inputs achieves "
            "60-75% cost reduction and 50-65% average latency reduction without sacrificing accuracy."
        ),
    },
]


SEED_DOC_IDS = frozenset(item["doc_id"] for item in SEED_DOCUMENTS)


class HybridVectorStore:
    """Hybrid TF-IDF vector store with SQLite persistence for uploaded documents."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path: Path = Path(db_path) if db_path else settings.db_path
        self.docs: Dict[str, KnowledgeDoc] = {}
        self._chunk_records: List[Tuple[str, str, str, str]] = []  # (doc_id, title, category, chunk)
        self._word_vectorizer: TfidfVectorizer | None = None
        self._char_vectorizer: TfidfVectorizer | None = None
        self._word_matrix = None
        self._char_matrix = None
        self._init_db()
        self._load_seed_and_persisted_documents()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _chunk_text(self, text: str, max_words: int = 85, overlap: int = 20) -> List[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for sent in sentences:
            words = sent.split()
            if current_len + len(words) > max_words and current:
                chunks.append(" ".join(current))
                overlap_words = " ".join(current).split()[-overlap:]
                current = [" ".join(overlap_words), sent] if overlap_words else [sent]
                current_len = sum(len(x.split()) for x in current)
            else:
                current.append(sent)
                current_len += len(words)
        if current:
            chunks.append(" ".join(current))
        return chunks or [cleaned]

    def _load_seed_and_persisted_documents(self) -> None:
        for item in SEED_DOCUMENTS:
            self.add_document(
                title=item["title"],
                category=item["category"],
                content=item["content"],
                doc_id=item["doc_id"],
                rebuild=False,
                persist=False,
            )
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, category, content FROM rag_documents ORDER BY created_at ASC"
            ).fetchall()
        for r in rows:
            self.add_document(
                title=str(r["title"]),
                category=str(r["category"]),
                content=str(r["content"]),
                doc_id=str(r["doc_id"]),
                rebuild=False,
                persist=False,
            )
        self._rebuild_index()

    def add_document(
        self,
        title: str,
        category: str,
        content: str,
        doc_id: str | None = None,
        rebuild: bool = True,
        persist: bool = True,
    ) -> KnowledgeDoc:
        if not doc_id:
            digest = hashlib.sha1(f"{title}-{time.time()}".encode()).hexdigest()[:8]
            doc_id = f"doc-{digest}"
        chunks = self._chunk_text(content)
        doc = KnowledgeDoc(
            doc_id=doc_id,
            title=title.strip(),
            category=category.strip() or "Custom",
            content=content.strip(),
            chunks=chunks,
        )
        self.docs[doc_id] = doc
        if persist and doc_id not in SEED_DOC_IDS:
            now = datetime.now(timezone.utc).isoformat()
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rag_documents (doc_id, title, category, content, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (doc.doc_id, doc.title, doc.category, doc.content, now),
                )
        if rebuild:
            self._rebuild_index()
        return doc

    def add_pdf_bytes(
        self,
        filename: str,
        data: bytes,
        category: str = "Uploaded PDF",
        persist: bool = True,
    ) -> KnowledgeDoc:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        if len(text) < 20:
            raise ValueError("Could not extract readable text from PDF.")
        return self.add_document(title=filename, category=category, content=text, persist=persist)

    def delete_document(self, doc_id: str, persist: bool = True) -> bool:
        if doc_id not in self.docs:
            return False
        del self.docs[doc_id]
        if persist:
            with self._connect() as conn:
                conn.execute("DELETE FROM rag_documents WHERE doc_id = ?", (doc_id,))
        self._rebuild_index()
        return True

    def _rebuild_index(self) -> None:
        self._chunk_records = []
        corpus: List[str] = []
        for doc in self.docs.values():
            for chunk in doc.chunks:
                self._chunk_records.append((doc.doc_id, doc.title, doc.category, chunk))
                corpus.append(f"{doc.title} {doc.category} {chunk}")

        if not corpus:
            self._word_matrix = None
            self._char_matrix = None
            return

        self._word_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8000,
        )
        self._char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=12000,
        )
        self._word_matrix = self._word_vectorizer.fit_transform(corpus)
        self._char_matrix = self._char_vectorizer.fit_transform(corpus)

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_similarity: float = 0.08,
    ) -> Tuple[List[RetrievedChunk], float, float]:
        t0 = time.perf_counter()
        if not self._chunk_records or self._word_matrix is None or self._char_matrix is None:
            return [], 0.0, 0.0

        q_word = self._word_vectorizer.transform([query])
        q_char = self._char_vectorizer.transform([query])
        word_sims = cosine_similarity(q_word, self._word_matrix).flatten()
        char_sims = cosine_similarity(q_char, self._char_matrix).flatten()

        # Weighted hybrid score: word-level precision + character n-gram recall
        combined = 0.72 * word_sims + 0.28 * char_sims
        top_indices = np.argsort(combined)[::-1][:top_k]
        max_sim = float(combined[top_indices[0]]) if len(top_indices) > 0 else 0.0

        results: List[RetrievedChunk] = []
        for idx in top_indices:
            score = float(combined[idx])
            if score >= min_similarity:
                doc_id, title, category, chunk_text = self._chunk_records[idx]
                results.append(
                    RetrievedChunk(
                        doc_id=doc_id,
                        title=title,
                        category=category,
                        chunk_text=chunk_text,
                        similarity=round(score, 4),
                    )
                )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return results, round(max_sim, 4), latency_ms

    def list_documents(self) -> List[Dict]:
        return [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "category": doc.category,
                "chunk_count": len(doc.chunks),
                "word_count": len(doc.content.split()),
                "preview": doc.content[:180] + ("..." if len(doc.content) > 180 else ""),
            }
            for doc in self.docs.values()
        ]

    def stats(self) -> Dict:
        vocab_size = (
            len(self._word_vectorizer.vocabulary_) if self._word_vectorizer else 0
        ) + (len(self._char_vectorizer.vocabulary_) if self._char_vectorizer else 0)
        return {
            "embedding_engine": "Hybrid Word(1-2gram) + Subword(3-5char) TF-IDF Dense Cosine",
            "vector_dimensions": vocab_size,
            "document_count": len(self.docs),
            "chunk_count": len(self._chunk_records),
            "storage": "SQLite Persistence + Hybrid TF-IDF Index (CPU, <3ms query latency)",
        }


rag_store = HybridVectorStore()
