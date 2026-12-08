# NeuroRoute — Self-Optimizing AI Inference Architecture

An adaptive AI inference gateway and multi-step orchestration engine that routes each query across Groq LPU model tiers, local SQLite-backed Hybrid TF-IDF RAG, hardened Web RAG, deterministic AST math tools, and a plugin worker DAG — with truthful execution accounting, a `scikit-learn` `LogisticRegression` complexity router, and a hardened held-out evaluation harness.

- **Live Frontend:** https://neuro-route-ten.vercel.app/
- **Live Backend API & Swagger Docs:** https://neuro-route-gcp8.vercel.app/docs
- **Youtube Demo:** https://youtu.be/6L0Um349g44

---

## Architecture Overview

Instead of sending every query to a single expensive model, NeuroRoute chooses the lightest execution path that can answer accurately within per-request cost and latency budgets, and escalates or delegates only when needed.

```mermaid
flowchart LR
    A["Input (Text / Image / Audio)"] --> B["Feature Extraction + LogisticRegression Router"]
    B --> C{"Routing Mode"}
    C -- "Adaptive (Default)" --> D["Parallel Evidence (Local RAG / Web RAG / AST Math / Vision)"]
    D --> E["Tiered Groq Execution (Small -> Medium -> Large)"]
    E --> F["Multi-Signal Confidence Check"]
    F -- "Passed" --> G["Answer + SQLite Telemetry"]
    F -- "Low Confidence & Within Budget" --> H["Next-Tier Escalation (+ Optional Verifier)"]
    H --> G
    C -- "Multi-Step Team (Auto / Forced)" --> I["Orchestration Gate + JSON Planner"]
    I -- "Simple Query (Auto)" --> D
    I -- "Complex DAG (2-5 Subtasks)" --> J["Topological Worker Executor + Budget & Loop Guards"]
    J --> K["Conditional Critic (Risk / Failure / Disagreement, Max 1 Retry)"]
    K --> G
```

---

## Core Capabilities

### 1. Tiered Groq LPU Fleet & Truthful Accounting
Pricing is strictly monotonic across tiers (`small < medium < large`), every attempt and retry is billed in `total_cost_usd` (including failed/escalated attempts, planner calls, critic calls, and reasoning tokens), and live mode never silently fabricates a simulated answer on API errors (429/5xx use exponential backoff; 403/404 fall back cleanly to configured alternate models and bill at the executed model's rate):

| Tier | Primary Model | Fallbacks | Published Rate (Input / Output per 1M) |
| :--- | :--- | :--- | :--- |
| **Small (Fast)** | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` | `$0.17` / `$0.36` |
| **Medium (Balanced)** | `openai/gpt-oss-120b` | `qwen/qwen3.8-27b`, `openai/gpt-oss-20b` | `$0.33` / `$0.71` |
| **Large (Strong)** | `qwen/qwen3.8-27b` | `openai/gpt-oss-120b` | `$0.80` / `$4.00` |
| **Verifier / Judge / Vision** | `qwen/qwen3.8-27b` | `openai/gpt-oss-120b`, `openai/gpt-oss-20b` | `$0.80` / `$4.00` |
| **Audio (STT)** | `whisper-large-v3-turbo` | `whisper-large-v3` | `$0.04` / hour |

*All tier model IDs can be overridden via environment variables (`NEUROROUTE_MODEL_SMALL`, `NEUROROUTE_MODEL_MEDIUM`, `NEUROROUTE_MODEL_LARGE`, `NEUROROUTE_MODEL_VERIFIER`, `NEUROROUTE_MODEL_JUDGE`, `NEUROROUTE_MODEL_VISION`, `NEUROROUTE_MODEL_AUDIO`, `NEUROROUTE_PLANNER_TIER`).*

### 2. Learned Complexity Router (`backend/app/learned_router.py`)
- Replaces hand-written additive scoring weights with a `scikit-learn` `StandardScaler + LogisticRegression` classifier over 12 interpretable query features (length, clause structure, code syntax, reasoning markers, risk level, RAG cosine similarity, tool/web/multimodal needs, numeric density).
- Fits in **< 2 ms** on CPU (timed across 30 runs: `p50 = 0.66 ms, max = 0.82 ms` on 24 samples; `p50 = 0.87 ms, max = 1.91 ms` on 216 samples — well under 50 ms).
- Starts from an explicitly labeled `bootstrap_prior` and retrains on real telemetry runs (`learned_from_telemetry`) via `POST /api/router/train`, with weights inspectable at `GET /api/router/status`.
- All demo-specific shortcuts (riddle trap lists, hardcoded riddle checks, and hardcoded SLA percentage tables) have been removed.

### 3. Plugin Multi-Step Orchestration Layer (`backend/app/orchestration/`)
Opt-in via `mode="orchestrated_auto"` or `mode="orchestrated_forced"` (available in the UI under **Options → Routing mode** without changing default `adaptive` behavior):
- **Router-Bypass Gate**: In `orchestrated_auto`, simple single-step questions bypass planning completely (0 planner calls).
- **Plugin `WorkerRegistry`**: Fixed global tool whitelist (`rag_search`, `calculator`, `web_search`, `python_sandbox`), JSON schema validation, and TF-IDF top-5 worker selection for the planner. Adding a new worker requires zero changes to the planner or executor.
- **Built-in Workers**:
  - `document_retriever` (`rag_search`) — Local hybrid TF-IDF search over uploaded & sample docs.
  - `calculator` (`calculator`) — General-purpose AST math, compound/simple interest, explicit `X% of Y`, and statistics.
  - `web_researcher` (`web_search`) — Hardened public web search with PII redaction and sanitization.
  - `writer_reasoner` (no tools) — Multi-step analysis and synthesis over delimited upstream data.
  - `specialist` (`rag_search`, `calculator` only; **no tools by default**; rejects `python_sandbox` and `web_search`; role prompt capped at 300 chars).
  - `code_runner` — Registered as a **disabled stub** returning `"not enabled"` (no unisolated local code execution).
- **JSON Planner**: Single cheap-model call using JSON output mode (`response_format={"type": "json_object"}`), strict Pydantic + DAG validation (2–5 subtasks, acyclic, depth ≤ 3, tool permission enforcement), max 1 repair retry, and adaptive fallback with full planner cost/latency accounting.
- **Topological Executor, Budget Controller & Loop Guard**: Wave-by-wave parallel execution, per-worker timeouts, cost/latency/subtask/depth caps, SHA-256 `(worker, normalized_inputs)` duplicate-call blocking, and untrusted boundary delimiters (`<<<BEGIN_UNTRUSTED_WORKER_OUTPUT>>> ... <<<END_UNTRUSTED_WORKER_OUTPUT>>>`) across all inter-agent text.
- **Conditional Critic**: Runs **only** when a risk flag is set, a worker failed, or worker outputs disagree. Allows at most 1 single-subtask retry stepped up 1 tier, and logs verdicts and whether revisions helped.
- **SQLite Telemetry**: Tracks `planner_runs` (valid-plan, repair, fallback rates), `worker_runs` (per-worker, per-tier success & cost), and `critic_runs` (verdicts & revision-helped rate) at `GET /api/orchestration/telemetry`.

### 4. Local Hybrid RAG & Hardened Web RAG
- **Local RAG (`backend/app/rag_store.py`)**: Chunks documents at **85 words per chunk with 20-word overlap** (`_chunk_text`), indexes with hybrid word (1–2 gram) + character (3–5 gram) TF-IDF cosine similarity (**~0.5 ms** CPU search time: timed across 50 queries on the 6-document seed index at `p50 = 0.48 ms, max = 0.57 ms`, well under 3 ms), supports PDF/text upload, and persists custom uploads in SQLite (`rag_documents` table) so they survive restarts. Built-in sample documents are clearly badged as **Sample data** in the UI.
- **Hardened Web RAG (`backend/app/web_search.py`)**: Redacts emails, phone numbers, SSNs, card numbers, UUIDs, API keys, and ID-like tokens from outgoing search queries; strips HTML/scripts, caps excerpt length, neutralizes delimiter spoofing, wraps excerpts as untrusted data, and never fabricates citations when no results are found.

### 5. Plain-Language UI & Interactive Compare
- Four clean screens (**Ask**, **Compare**, **Documents**, **Learning**) in a dark neo-brutalist theme (`Archivo`, `Inter`, `JetBrains Mono`), with technical details, raw orchestration plans, and worker metrics tucked inside collapsed **Advanced** sections.
- Live streaming progress on **Ask** and **Compare**, **Test connection** in Connection settings, truthful **Live / Demo / Mixed** badges, and explicit **Estimated vs always-large** labels on single-run estimates.

---

## Hardened Held-Out Evaluation Harness (`backend/eval_harness.py`)

Designed for rigorous offline/live evaluation on your own held-out `dev` and `test` datasets:
- Freezes the online optimizer (`self_optimizer.frozen = True`) and redirects SQLite writes to an isolated temporary DB so main telemetry and persisted documents are untouched.
- Enforces explicit `split: dev | test` metadata and refuses `--calibrate` on `test` / `locked-test`.
- Web search is **off by default** (`--web` enables equal access across all setups).
- Supports all 6 setups (`always_small`, `always_medium`, `always_large`, `adaptive`, `orchestrated_auto`, `orchestrated_forced`) with identical cost/latency accounting, `--setups` filtering, `--repeats`, `--pace`, atomic `--checkpoint` resume, oracle (`>= 2 of 3` repeats) + unsolved reporting, and aggregate-only stdout (never prints question text or gold answers).

```bash
cd backend
uv run python eval_harness.py \
  --dataset /path/to/dev_questions.yaml \
  --repeats 3 \
  --pace 0.5 \
  --checkpoint /tmp/eval_ckpt.json
```

---

## Tech Stack

- **Backend**: Python 3.12 (`uv`), FastAPI, SSE streaming, `httpx`, Pydantic v2, `scikit-learn`, `numpy`, `pypdf`, SQLite
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons, custom SVG DAG visualizer
- **Deployment**: Vercel (separate frontend and FastAPI serverless backend projects with explicit CORS & `/tmp` SQLite fallback when `VERCEL` is set)

---

## Local Quickstart

### 1. Configure Environment
```bash
cp backend/.env.example backend/.env
# Add GROQ_API_KEY=gsk_... to backend/.env
# (Optional: leave blank to run in offline Demo mode, or enter a key in Connection settings)
```

### 2. Run Backend & Frontend
```bash
chmod +x run_dev.sh
./run_dev.sh
```
Or run in two terminals:
```bash
# Terminal 1 — Backend (http://localhost:8000)
cd backend && uv sync --python 3.12 --extra dev && uv run uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend (http://localhost:5173)
cd frontend && npm install && npm run dev
```

### 3. Run Automated Tests & Frontend Build
```bash
# Backend test suite (36 automated tests + 1 optional live Groq smoke test)
cd backend && .venv/bin/pytest tests -v

# Frontend TypeScript check & production build
cd frontend && npm run build
```

---

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, execution mode, active models, RAG stats, router status, and policy |
| `POST` | `/api/infer` / `/api/infer/stream` | Execute inference (`adaptive`, `fixed_*`, `orchestrated_auto`, `orchestrated_forced`) |
| `POST` | `/api/settings` & `/api/settings/test` | Update runtime key/mode and verify Groq API connectivity |
| `GET` / `POST` / `DELETE` | `/api/rag/documents`, `/api/rag/upload` | Manage SQLite-persisted documents & PDFs |
| `GET` / `POST` | `/api/router/status`, `/api/router/train` | Inspect and retrain the `LogisticRegression` complexity router |
| `GET` | `/api/orchestration/workers`, `/api/orchestration/telemetry` | List registered plugin workers and planner/critic/worker-tier telemetry |
| `GET` / `DELETE` | `/api/telemetry`, `/api/telemetry/history` | Inspect or clear recent run history |
| `POST` | `/api/benchmark/run` / `/api/benchmark/stream` | Run the 12-case interactive Compare suite |
