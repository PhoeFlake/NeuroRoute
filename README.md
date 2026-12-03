# NeuroRoute — Self-Optimizing AI Inference Architecture

> **SNH'26 (SpectoV National Hackathon 2026) · AI Track Submission**  
> An adaptive AI inference gateway that dynamically constructs, executes, verifies, and self-optimizes per-query computational graphs (DAGs) across Groq LPU model tiers, local Hybrid Vector RAG, sandboxed Python tools, and multimodal pipelines.

---

## The Problem

Most production AI applications use a rigid monolithic pipeline:

`Input → Fixed Large Model → Output`

This wastes 50–70% of inference spend and latency on routine queries while still failing on calculations, internal knowledge retrieval, multimodal inputs, and high-stakes verification.

## The NeuroRoute Solution

NeuroRoute replaces static routing with a **6-stage self-optimizing computational DAG engine**:

```mermaid
flowchart LR
    A["Input (Text / Image / Audio)"] --> B["Sub-10ms Complexity & Modality Estimator"]
    B --> C["Dynamic Model/Tool DAG Generator"]
    C --> D1["Groq Whisper V3 Turbo (Audio)"]
    C --> D2["Llama 4 Scout Vision (Image)"]
    C --> D3["Hybrid Vector RAG (Local CPU)"]
    C --> D4["Sandboxed Python AST Tools"]
    D1 & D2 & D3 & D4 --> E["Tiered Groq LPU Execution (8B / 70B / 120B)"]
    E --> F["Multi-Signal Confidence Check"]
    F -- "Conf >= Threshold" --> G["Early Termination + Online Policy Update"]
    F -- "Conf < Threshold & Within Budget" --> H["Live DAG Escalation (120B + 70B Cross-Verifier)"]
    H --> G
```

### Dynamic Decisions Made Per Request
1. **Model Tier Selection**: `llama-3.1-8b-instant` (Small) vs `llama-3.3-70b-versatile` (Medium) vs `openai/gpt-oss-120b` (Large).
2. **Retrieval Gating (RAG)**: Probes the local Hybrid Vector DB (`cosine >= threshold`) before deciding whether retrieval is needed.
3. **Multimodal Routing**: Dynamically spawns `meta-llama/llama-4-scout-17b-16e-instruct` for images and `whisper-large-v3-turbo` for uploaded/recorded voice.
4. **External Tool Invocation**: Executes deterministic AST-sandboxed Python tools (compound interest, SLA credits, statistics, math expressions) in parallel with RAG.
5. **Cross-Model Verification**: Routes high-risk clinical/security/compliance queries and escalated answers through an independent 70B Verifier judge.
6. **Computational Budget Control**: Enforces per-request max USD cost, latency SLA cap, max tokens, and max escalations.
7. **Early Termination vs. Live Escalation**: Stops immediately when confidence passes, or mutates the live DAG to escalate when uncertainty/traps are detected.
8. **Online Self-Optimization**: Persists telemetry to SQLite and continuously adapts complexity/confidence thresholds from escalation rates and user thumbs-up/down feedback.

---

## Verified Benchmark Results (12-Case Multi-Category Suite)

Measured across Easy QA, Enterprise RAG, Quantitative Tool Compute, Cognitive Escalation Traps, and High-Risk Clinical Verification (full JSON in [docs/benchmark_results.json](docs/benchmark_results.json)):

| Pipeline | Avg Latency | Total Cost (12 queries) | Total Tokens | Accuracy |
| :--- | ---: | ---: | ---: | ---: |
| **Fixed Small (`llama-3.1-8b-instant`)** | 147.3 ms | \$0.000098 | 1,661 | 41.7% |
| **Fixed Large (`120B + Always RAG + Verifier`)** | 1,694.4 ms | \$0.006702 | 12,178 | 67.9% |
| **NeuroRoute Adaptive DAG (Ours)** | **768.3 ms** | **\$0.002802** | **6,215** | **88.8%** |

**Measurable Improvements:**
- **-54.7% average latency** vs. Fixed Large
- **-58.2% inference cost** vs. Fixed Large
- **-49.0% total tokens** vs. Fixed Large
- **+47.1 percentage points accuracy** vs. Fixed Small (**+20.9 pts** vs. Fixed Large via deterministic tool grounding)
- **16.7% automatic escalation rate** (caught cognitive reflection traps on 8B and auto-escalated live to 120B + Verifier)

---

## Tech Stack

- **Backend**: Python 3.12 (`uv`), FastAPI, Server-Sent Events (SSE), `httpx`, Pydantic v2, SQLite
- **AI Inference Fleet**: Groq Cloud LPU (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-120b`, `meta-llama/llama-4-scout-17b-16e-instruct`, `whisper-large-v3-turbo`) + built-in offline Simulation Mode
- **RAG & Vector Search**: Local Hybrid Word (1–2 gram) + Subword (3–5 char) TF-IDF Cosine Sparse Matrix (`scikit-learn`, `numpy`, `pypdf`), < 3 ms CPU lookup
- **Tools**: Sandboxed Python AST expression, compound interest, SLA credit, and statistics evaluators
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons, custom animated SVG DAG Visualizer

---

## Quickstart

### 1. Configure Groq API Key (Optional — works offline in Simulation Mode too!)
```bash
cp backend/.env.example backend/.env
# Add your GROQ_API_KEY=gsk_... inside backend/.env
# (Or paste it live inside the UI Settings modal!)
```

### 2. Run Both Backend & Frontend
```bash
chmod +x run_dev.sh
./run_dev.sh
```
Or run manually in two terminals:
```bash
# Terminal 1 — Backend (http://localhost:8000)
cd backend && uv sync --python 3.12 --extra dev && uv run uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend (http://localhost:5173)
cd frontend && npm install && npm run dev
```

### 3. Run Automated Tests
```bash
cd backend && uv run pytest -v
```

---

## Submission Pack

- Full SNH'26 Slide Deck & AI Track Checklist: [docs/SNH26_PITCH_DECK.md](docs/SNH26_PITCH_DECK.md)
- Raw Verified Benchmark Export: [docs/benchmark_results.json](docs/benchmark_results.json)
