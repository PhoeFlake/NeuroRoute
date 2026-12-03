# SNH'26 Pitch Deck & AI Track Submission Pack — NeuroRoute

> Structured strictly in the official **SNH'26 PPT Format**: Sections `01` through `05` followed by the complete **AI Track Checklist** populated with real measured telemetry from our build.

---

## Slide 01 — Basic Information

- **Full Name:** `[Insert Participant / Team Lead Name]`
- **Track Name:** AI
- **Project ID:** `[Insert SNH'26 Registration / Project ID]`
- **Project Title:** **NeuroRoute: Self-Optimizing AI Inference Architecture**

---

## Slide 02 — Problem & Context

### Problem Statement
Modern AI deployments rely on a static, fixed inference topology (`Input → Monolithic Model → Output`). Every prompt—whether a 1-second factual lookup or a high-stakes clinical/financial decision—consumes the exact same compute budget, retrieval overhead, and model capacity.

### Target Users & Stakeholders
- **AI Platform & FinOps Teams** struggling with runaway LLM token costs and tail latency SLAs.
- **Enterprise SaaS & Support Copilots** needing grounded internal RAG answers and exact financial/SLA calculations without hallucination.
- **High-Stakes Verticals (Healthcare Triage, FinTech, Legal/Compliance)** requiring automatic cross-model verification and audit trails before serving outputs.

### Why This Problem Matters
- 55–65% of enterprise AI traffic consists of straightforward queries that waste **10x–20x compute** when sent to frontier models.
- Conversely, routing everything to small models causes silent failures on arithmetic, private knowledge, cognitive edge cases, and safety-critical advice.
- Organizations need an inference layer that **designs its own computational graph per input** and continuously learns from outcomes.

### Mapped Hackathon Challenge
**NeuroRoute: Self-Optimizing AI Inference Architecture** — Dynamic per-query model/tool/RAG/multimodal DAG generation, confidence estimation, automatic escalation, budget/latency governance, and measurable improvement over fixed pipelines.

---

## Slide 03 — Solution Overview

### Solution Architecture / Workflow Diagram

```mermaid
flowchart LR
    IN["Multimodal Input (Text / Image / Audio)"] --> EST["1. Complexity & Modality Estimator (<5ms)"]
    EST --> DAG["2. Dynamic DAG Generator"]
    DAG --> PAR["3. Parallel Execution: RAG + AST Tools + Vision/Whisper"]
    PAR --> LLM["4. Tiered Groq LPU (8B / 70B / 120B)"]
    LLM --> CONF["5. Multi-Signal Confidence Check"]
    CONF -- "Pass >= Threshold" --> DONE["Early Termination + Telemetry"]
    CONF -- "Fail & Budget OK" --> ESC["6. Live Escalation (120B + 70B Verifier)"]
    ESC --> OPT["Online Self-Optimizer (SQLite Policy Tuning)"]
    DONE --> OPT
```

### Key Technologies & Frameworks Leveraged
- **Inference Acceleration:** Groq Cloud LPU (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-120b`, `meta-llama/llama-4-scout-17b-16e-instruct`, `whisper-large-v3-turbo`)
- **Orchestration & Streaming API:** Python 3.12 (`uv`), FastAPI, AsyncIO parallel branches, Server-Sent Events (SSE), SQLite
- **Local Vector RAG & Tools:** Hybrid Word+Subword TF-IDF Cosine Sparse Index (`scikit-learn`, `numpy`, `pypdf`), Safe AST-Sandboxed Python Calculators
- **Observatory Dashboard:** React 18, TypeScript, Tailwind CSS, Recharts, Custom Interactive SVG Live DAG Visualizer

### What Was Built During the Hackathon
1. **End-to-End Adaptive DAG Engine** (`estimator.py`, `graph_builder.py`, `executor.py`) supporting 8 computational node types and parallel branch execution.
2. **Real-Time Confidence Check & Live Escalation Engine** that mutates the DAG mid-flight when a fast model exhibits uncertainty or cognitive-trap failure.
3. **Online Self-Optimizing Policy Engine** (`optimizer.py`) that logs telemetry to SQLite and automatically adapts complexity/confidence thresholds from escalation rates and user feedback.
4. **Interactive Full-Stack Observatory UI** with live animated DAG visualization, multimodal composer (Text + Image + Voice), RAG knowledge-base manager (with PDF upload), and automated 12-case Benchmark Arena.

---

## Slide 04 — Track-Specific Guidance (AI Track)

### AI Approach
**Adaptive Multi-Model Agentic Inference + Hybrid RAG + Multimodal (Vision & Speech) + LLM-as-a-Judge Verification + Online Policy Optimization**

### AI-Powered Components
1. **Hybrid Complexity & Modality Estimator:** Sub-10ms analyzer combining lexical/structural complexity, domain risk taxonomy, tool intent detection, multimodal flags, and a live semantic vector similarity probe against the knowledge base.
2. **Multi-Tier Groq LPU Fleet (6 Specialized Models):**
   - *Small Fast-Path:* `llama-3.1-8b-instant` (~560 tok/s, ~130ms)
   - *Medium Balanced:* `llama-3.3-70b-versatile` (~280 tok/s, RAG & synthesis)
   - *Large Reasoning:* `openai/gpt-oss-120b` (complex planning & escalated reasoning)
   - *Independent Verifier:* `llama-3.3-70b-versatile` (cross-model audit, critique & revision)
   - *Vision Encoder:* `meta-llama/llama-4-scout-17b-16e-instruct` (image/diagram analysis)
   - *Speech-to-Text:* `whisper-large-v3-turbo` (live voice & audio transcription)
3. **Hybrid Vector RAG Engine:** Word (1–2 gram) + Character Subword (3–5 gram) sparse cosine retrieval (<3ms CPU latency) with chunk citations and live PDF/TXT ingestion.
4. **Sandboxed Tool Execution:** Deterministic AST-parsed Python evaluators eliminating LLM arithmetic hallucinations.
5. **Multi-Signal Confidence Estimator & Auto-Escalator:** Scores lexical certainty, response adequacy, RAG/tool evidence grounding, and tier-complexity fit; escalates dynamically within user-configured USD/latency caps.
6. **Online Self-Optimizer:** Adjusts `small→medium`, `medium→large`, and confidence guard thresholds from real execution outcomes and human feedback.

---

## Slide 05 — Impact & Demo Summary

### Expected Impact & Value
- **58.2% Lower Inference Cost** (\$0.00280 vs. \$0.00670 across our 12-case benchmark vs. Fixed Large).
- **54.7% Faster Average Latency** (768.3 ms vs. 1,694.4 ms vs. Fixed Large).
- **49.0% Fewer Tokens Consumed** (6,215 vs. 12,178 tokens vs. Fixed Large).
- **+47.1% Accuracy Gain** over Fixed Small (88.8% vs. 41.7%) and **+20.9% over Fixed Large** (67.9%) via deterministic tool execution.

### Key Differentiators & Innovation
- **True Dynamic DAG Generation (Not Just a 1-Hop Router):** Constructs parallel multi-branch execution graphs (e.g., `RAG || Tool → 70B`) and **mutates the graph live** during confidence escalation.
- **Visible Self-Optimization Loop:** Judges can thumbs-down an under-routed response or click *"Optimize Now"* and immediately watch routing thresholds adapt in real time.
- **Zero-Failure Dual Mode:** Runs live against Groq LPU API with runtime key entry AND includes a deterministic Simulation Mode fallback.

### Demo Flow Overview (What the Jury Should Notice)
1. **Easy Fast-Path (~132 ms):** Click *"Easy Fast-Path"* → observe 3-node DAG (`Estimator → 8B Instant → Confidence Check`) with early exit and >95% cost savings.
2. **Parallel RAG + Tool (~540 ms):** Click *"Enterprise RAG"* → watch `Hybrid Vector RAG` and `SLA Credit Calculator` execute in parallel before `70B Versatile` synthesis with clickable citations.
3. **Live Auto-Escalation (The "Wow" Moment):** Click *"Live Auto-Escalation"* (Bat & Ball trap) → watch `8B Instant` fail the Confidence Check and dynamically sprout glowing amber escalation edges to `GPT-OSS 120B` + `70B Cross-Verifier` to arrive at the verified `$0.05` answer.
4. **High-Risk Clinical Verification:** Click *"High-Risk Clinical"* → observe automatic risk classification triggering `Clinical RAG + 120B + 70B Verifier` audit.
5. **Benchmark Arena & Self-Optimizer:** Switch to **Benchmark Arena** → run all 12 cases live across Adaptive vs. Fixed Small vs. Fixed Large → inspect charts & policy adaptation audit log.

---

## AI Track Checklist (SNH'26 Mandatory Details)

| Checklist Item | NeuroRoute Verified Specification |
| :--- | :--- |
| **Models Used** | 1. `llama-3.1-8b-instant` (Small Fast-Path)<br>2. `llama-3.3-70b-versatile` (Medium Synthesis & Independent Verifier)<br>3. `openai/gpt-oss-120b` (Large Reasoning / Escalation)<br>4. `meta-llama/llama-4-scout-17b-16e-instruct` (Vision Encoder)<br>5. `whisper-large-v3-turbo` (Audio STT) |
| **Model / Provider** | **Groq Cloud (Groq LPU Inference Engine)** via OpenAI-compatible REST API; local `scikit-learn` / `numpy` CPU vector embeddings |
| **Dataset(s)** | 1. **Pre-seeded 6-Document Enterprise/Clinical/Financial Corpus** (Cloud SLA Policy, Clinical Pharmacology Warfarin-NSAID Triage, Q3 FY2026 Unit Economics, NeuroRoute Architecture Spec, Zero-Trust AI Security Handbook, LLM Quantization Notes).<br>2. **12-Case Multi-Category Benchmark Suite** (`docs/benchmark_results.json`) spanning Easy QA (3), RAG Knowledge (3), Quantitative Tool Compute (3), Cognitive Escalation Traps (2), and High-Risk Clinical Verification (1). |
| **Fine-Tuning Details** | **Zero weight fine-tuning required** — uses zero-shot/structured-prompted multi-tier routing + **Online Threshold Policy Self-Optimization** (lightweight bandit/EMA adaptation of routing and confidence thresholds stored in SQLite). |
| **Training Time** | **0 minutes offline GPU training**; online policy threshold updates execute in **< 2 ms** per feedback/run event on CPU. |
| **Token Usage (3 Representative Scenarios)** | 1. **Easy QA** (*"What is the capital of Japan?"*): **101 tokens** (8B Instant) vs. 244 tokens Fixed Large (**-58.6%**).<br>2. **Moderate RAG + Tool** (*"NeuroRoute Cloud Q3 FY2026 ARR, gross margin & COGS savings?"*): **305 tokens** (RAG + Tool + 70B) vs. 798 tokens Fixed Large (**-61.8%**).<br>3. **High-Risk Verified** (*"Warfarin + Ibuprofen in CKD Stage 3 safeguards"*): **1,913 tokens** (Clinical RAG + 120B + 70B Verifier) with full safety audit.<br>*(Bonus — Auto-Escalation Trap "Bat & Ball": **690 tokens** across 8B → Escalated 120B + 70B Verifier vs. 857 Fixed Large.)* |
| **End-to-End Latency** | - **Easy Path:** **132.7 ms**<br>- **Moderate RAG + Medium Path:** **541.4 ms**<br>- **Live Auto-Escalation Path:** **1,769.0 ms**<br>- **High-Risk Multi-Model + Verification:** **1,952.2 ms**<br>- **12-Case Benchmark Average:** **768.3 ms** (vs. **1,694.4 ms** Fixed Large — **54.7% faster**) |
| **GPU Used + VRAM / Memory** | **Cloud LPU Inference:** Hosted on **Groq LPU** (no local GPU required).<br>**Local Host Footprint:** Runs on standard CPU (Apple Silicon / x86_64), **< 180 MB RAM** for FastAPI + Hybrid Vector Store + SQLite. |
| **Embedding / Vector DB Details** | **Hybrid Word (1–2 gram) + Character Subword (3–5 gram) TF-IDF Dense Cosine Sparse Matrix** (`scikit-learn` + `scipy` sparse), ~2,500–20,000 dynamic dimensions, **< 3 ms** CPU retrieval latency, live TXT/MD/PDF chunking (`85-word window, 20-word overlap`). |
| **RAG / Agent / Multimodal Pipeline Details** | **6-Stage Adaptive DAG:** Audio (`Whisper V3 Turbo`) → Sub-10ms Complexity & Cosine RAG Probe → Parallel Branch Execution (`Vision Encoder` ‖ `Hybrid RAG` ‖ `Sandboxed AST Tools`) → Tiered LLM Synthesis (`8B/70B/120B`) → Multi-Signal Confidence Evaluator → Automatic Live DAG Escalation + Cross-Model 70B Verification + Online SQLite Self-Optimizer. |
