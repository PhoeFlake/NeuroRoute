"""FastAPI application for NeuroRoute: Self-Optimizing AI Inference Architecture."""

from __future__ import annotations

import asyncio
import json
import os
from typing import AsyncGenerator, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .benchmark import (
    BENCHMARK_DATASET,
    QUICK_BENCHMARK_INDICES,
    run_benchmark_case_mode,
    run_benchmark_suite,
    run_single_benchmark_case,
)
from .config import GROQ_PRICING_SOURCE, settings
from .executor import executor
from .groq_client import GroqAPIError, groq_client
from .learned_router import learned_router
from .optimizer import self_optimizer
from .rag_store import rag_store
from .schemas import (
    BenchmarkCalibrationRequest,
    BenchmarkSummary,
    DocumentCreateRequest,
    FeedbackRequest,
    InferenceRequest,
    InferenceResponse,
    PolicyState,
    SettingsUpdateRequest,
)

app = FastAPI(
    title="NeuroRoute — Self-Optimizing AI Inference Architecture",
    version="1.0.0",
    description=(
        "Adaptive AI inference engine that dynamically constructs and executes "
        "per-query computational graphs (DAGs) with confidence checks, live escalation, "
        "Groq LPU multi-tier routing, hybrid RAG, sandboxed tools, and online self-optimization."
    ),
)

DEFAULT_CORS_ORIGINS: List[str] = [
    "https://neuro-route-ten.vercel.app",
    "https://neuro-route-gcp8.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
]
_extra_cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
ALLOWED_CORS_ORIGINS: List[str] = list(dict.fromkeys(DEFAULT_CORS_ORIGINS + _extra_cors_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_origin_regex=r"^https://neuro-route-[a-z0-9-]+\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


DEMO_PRESETS: List[Dict] = [
    {
        "id": "preset-easy",
        "title": "Easy Fast-Path",
        "badge": "~120ms · 8B Instant",
        "color": "emerald",
        "query": "What is the capital of Japan?",
        "expected_behavior": "Routes directly to Llama 3.1 8B Instant with early termination.",
        "force_escalation_demo": False,
    },
    {
        "id": "preset-rag",
        "title": "Enterprise RAG",
        "badge": "~450ms · RAG + 70B",
        "color": "cyan",
        "query": "According to our Enterprise Cloud SLA policy, what service credit applies when Tier-1 monthly uptime drops to 98.2% on a $48,000 invoice?",
        "expected_behavior": "Runs Hybrid Vector RAG + SLA Credit Calculator in parallel, then synthesizes on 70B.",
        "force_escalation_demo": False,
    },
    {
        "id": "preset-tool",
        "title": "Math & Finance Tool",
        "badge": "AST Sandbox + LLM",
        "color": "violet",
        "query": "Calculate compound interest on $48,500 at 7.35% compounded monthly for 9 years and compare to simple interest.",
        "expected_behavior": "Invokes deterministic Python AST financial calculator before LLM formatting.",
        "force_escalation_demo": False,
    },
    {
        "id": "preset-escalate",
        "title": "Live Auto-Escalation",
        "badge": "8B -> Low Conf -> 120B + Verifier",
        "color": "amber",
        "query": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "expected_behavior": "Starts on fast tier and escalates automatically if answer confidence is low.",
        "force_escalation_demo": False,
    },
    {
        "id": "preset-highrisk",
        "title": "High-Risk Clinical",
        "badge": "RAG + 120B + 70B Verifier",
        "color": "rose",
        "query": "Evaluate the clinical drug interaction risk between Warfarin and Ibuprofen for a 72-year-old patient with CKD Stage 3 and propose mandatory clinical escalation safeguards.",
        "expected_behavior": "Detects high clinical risk: runs Clinical Pharmacology RAG + GPT-OSS 120B + independent 70B Verifier.",
        "force_escalation_demo": False,
    },
]


@app.get("/api/health")
async def health() -> Dict:
    return {
        "status": "ok",
        "service": "NeuroRoute Inference Engine",
        "execution_mode": "live_groq" if settings.is_live else "simulation",
        "has_groq_key": bool(settings.groq_api_key),
        "force_simulation": settings.force_simulation,
        "pricing_source": GROQ_PRICING_SOURCE,
        "calibrated_baseline": self_optimizer.get_calibrated_large_baseline(),
        "models": settings.model_registry_summary(),
        "rag_stats": rag_store.stats(),
        "router": learned_router.status(),
        "policy": self_optimizer.get_policy_state().model_dump(),
    }


@app.get("/api/presets")
async def get_presets() -> Dict:
    return {"presets": DEMO_PRESETS}


@app.post("/api/settings")
async def update_settings(payload: SettingsUpdateRequest) -> Dict:
    settings.set_runtime_key(payload.groq_api_key, payload.force_simulation)
    live_models = await groq_client.list_live_models() if settings.is_live else []
    return {
        "status": "updated",
        "execution_mode": "live_groq" if settings.is_live else "simulation",
        "has_groq_key": bool(settings.groq_api_key),
        "force_simulation": settings.force_simulation,
        "verified_live_models_count": len(live_models),
        "verified_live_models": live_models[:20],
    }


@app.post("/api/settings/test")
async def test_groq_connection(payload: SettingsUpdateRequest) -> Dict:
    return await groq_client.test_connection(payload.groq_api_key)


@app.post("/api/infer", response_model=InferenceResponse)
async def infer(request: InferenceRequest) -> InferenceResponse:
    try:
        return await executor.execute(request)
    except GroqAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/infer/stream")
async def infer_stream(request: InferenceRequest) -> StreamingResponse:
    """Stream real-time DAG node execution and escalation events over SSE."""
    queue: asyncio.Queue[Dict | None] = asyncio.Queue()

    async def on_event(evt: Dict) -> None:
        await queue.put(evt)

    async def runner() -> None:
        try:
            await executor.execute(request, on_event=on_event)
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            await queue.put(None)

    asyncio.create_task(runner())

    async def event_generator() -> AsyncGenerator[str, None]:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/feedback", response_model=PolicyState)
async def submit_feedback(payload: FeedbackRequest) -> PolicyState:
    return self_optimizer.record_feedback(payload.run_id, payload.helpful, payload.comment)


@app.get("/api/telemetry")
async def get_telemetry(limit: int = 25) -> Dict:
    return self_optimizer.get_telemetry_summary(limit=limit)


@app.get("/api/orchestration/workers")
async def list_orchestration_workers() -> Dict:
    from .orchestration import orchestration_runner

    specs = orchestration_runner.registry.list_specs(include_disabled=True)
    return {
        "planner_tier": orchestration_runner.planner.planner_tier,
        "planner_model": settings.models[orchestration_runner.planner.planner_tier].model_id,
        "workers": [s.model_dump() for s in specs],
    }


@app.get("/api/orchestration/telemetry")
async def get_orchestration_telemetry(limit: int = 200) -> Dict:
    return self_optimizer.get_orchestration_telemetry(limit=limit)


@app.get("/api/router/status")
async def get_router_status() -> Dict:
    return learned_router.status()


@app.post("/api/router/train")
async def train_router() -> Dict:
    return learned_router.train_from_sqlite(self_optimizer.db_path)


@app.delete("/api/telemetry/history")
async def clear_telemetry_history() -> Dict:
    return self_optimizer.clear_history()


@app.post("/api/policy/optimize", response_model=PolicyState)
async def optimize_policy() -> PolicyState:
    return self_optimizer.run_batch_optimization()


@app.post("/api/policy/reset", response_model=PolicyState)
async def reset_policy() -> PolicyState:
    return self_optimizer.reset_policy()


@app.get("/api/rag/documents")
async def list_rag_documents() -> Dict:
    return {
        "stats": rag_store.stats(),
        "documents": rag_store.list_documents(),
    }


@app.post("/api/rag/documents")
async def add_rag_document(payload: DocumentCreateRequest) -> Dict:
    doc = rag_store.add_document(
        title=payload.title,
        category=payload.category,
        content=payload.content,
    )
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "chunk_count": len(doc.chunks),
        "stats": rag_store.stats(),
    }


@app.post("/api/rag/upload")
async def upload_rag_file(
    file: UploadFile = File(...),
    category: str = Form(default="Uploaded"),
) -> Dict:
    raw = await file.read()
    filename = file.filename or "document.txt"
    try:
        if filename.lower().endswith(".pdf"):
            doc = rag_store.add_pdf_bytes(filename, raw, category=category)
        else:
            text = raw.decode("utf-8", errors="ignore")
            if len(text.strip()) < 20:
                raise ValueError("Uploaded text file must contain at least 20 characters.")
            doc = rag_store.add_document(title=filename, category=category, content=text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "chunk_count": len(doc.chunks),
        "stats": rag_store.stats(),
    }


@app.delete("/api/rag/documents/{doc_id}")
async def delete_rag_document(doc_id: str) -> Dict:
    if not rag_store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": doc_id, "stats": rag_store.stats()}


@app.get("/api/rag/search")
async def search_rag(q: str, top_k: int = 3) -> Dict:
    chunks, max_sim, lat_ms = rag_store.search(q, top_k=top_k, min_similarity=0.04)
    return {
        "query": q,
        "top_similarity": max_sim,
        "latency_ms": lat_ms,
        "results": [c.model_dump() for c in chunks],
    }


@app.get("/api/benchmark/dataset")
async def get_benchmark_dataset() -> Dict:
    return {
        "count": len(BENCHMARK_DATASET),
        "quick_indices": QUICK_BENCHMARK_INDICES,
        "cases": BENCHMARK_DATASET,
    }


@app.post("/api/benchmark/run", response_model=BenchmarkSummary)
async def trigger_benchmark(max_cases: int | None = None) -> BenchmarkSummary:
    return await run_benchmark_suite(max_cases=max_cases)


@app.post("/api/benchmark/case/{case_index}")
async def run_benchmark_single_case(case_index: int) -> Dict:
    try:
        res = await run_single_benchmark_case(case_index)
    except IndexError as exc:
        raise HTTPException(status_code=404, detail="Benchmark case index out of range") from exc
    except GroqAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return {
        "case_index": res["case_index"],
        "total_cases": res["total_cases"],
        "case": res["case"].model_dump(),
        "observed_modes": res["observed_modes"],
        "graders_used": res["graders_used"],
        "judge_cost_usd": res["judge_cost_usd"],
        "judge_model": res["judge_model"],
    }


@app.post("/api/benchmark/case/{case_index}/mode/{mode}")
async def run_benchmark_single_mode(case_index: int, mode: str) -> Dict:
    if mode not in ("adaptive", "fixed_small", "fixed_large"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported benchmark mode. Choose adaptive, fixed_small, or fixed_large.",
        )
    try:
        return await run_benchmark_case_mode(case_index, mode)  # type: ignore[arg-type]
    except IndexError as exc:
        raise HTTPException(status_code=404, detail="Benchmark case index out of range") from exc
    except GroqAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/benchmark/calibrate")
async def calibrate_benchmark_baseline(payload: BenchmarkCalibrationRequest) -> Dict:
    self_optimizer.record_benchmark_calibration(
        avg_large_cost_usd=payload.avg_large_cost_usd,
        avg_large_latency_ms=payload.avg_large_latency_ms,
        avg_large_tokens=payload.avg_large_tokens,
        execution_mode=payload.execution_mode,
    )
    return {"status": "calibrated"}


@app.post("/api/benchmark/stream")
async def stream_benchmark(max_cases: int | None = None) -> StreamingResponse:
    """Stream per-question progress over SSE while running the 12-case comparison."""
    queue: asyncio.Queue[Dict | None] = asyncio.Queue()

    async def on_progress(evt: Dict) -> None:
        await queue.put(evt)

    async def runner() -> None:
        try:
            summary = await run_benchmark_suite(max_cases=max_cases, on_progress=on_progress)
            await queue.put({"type": "completed", "summary": summary.model_dump()})
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            await queue.put(None)

    asyncio.create_task(runner())

    async def event_generator() -> AsyncGenerator[str, None]:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
