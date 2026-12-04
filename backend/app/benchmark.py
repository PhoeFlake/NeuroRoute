"""Side-by-side Benchmark Suite: NeuroRoute Adaptive vs Fixed Small vs Fixed Large."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .config import settings
from .executor import executor
from .schemas import (
    BenchmarkCaseResult,
    BenchmarkSummary,
    BudgetConfig,
    InferenceRequest,
)


BENCHMARK_DATASET: List[Dict] = [
    # --- Category 1: Easy Direct Queries (should stay Small ~120ms) ---
    {
        "case_id": "easy-01",
        "category": "Easy QA",
        "query": "What is the capital of Japan?",
        "expected_keywords": ["tokyo"],
    },
    {
        "case_id": "easy-02",
        "category": "Easy QA",
        "query": "Briefly define photosynthesis in one sentence.",
        "expected_keywords": ["sunlight", "glucose", "oxygen"],
    },
    {
        "case_id": "easy-03",
        "category": "Easy QA",
        "query": "What does HTTP status code 404 mean?",
        "expected_keywords": ["not found"],
    },
    # --- Category 2: Knowledge-Base RAG Queries ---
    {
        "case_id": "rag-01",
        "category": "RAG Knowledge",
        "query": "According to our Enterprise Cloud SLA policy, what service credit applies when Tier-1 uptime drops between 99.00% and 95.00%?",
        "expected_keywords": ["25%", "99.00", "credit"],
    },
    {
        "case_id": "rag-02",
        "category": "RAG Knowledge",
        "query": "What was NeuroRoute Cloud's Q3 FY2026 ARR, gross margin, and inference COGS savings?",
        "expected_keywords": ["18.4", "79.4%", "70.4%"],
    },
    {
        "case_id": "rag-03",
        "category": "RAG Knowledge",
        "query": "What audit log retention period and PII rules are mandated in our Zero-Trust AI Security Handbook?",
        "expected_keywords": ["90 days", "pii", "sandbox"],
    },
    # --- Category 3: Deterministic Quantitative Tool Queries ---
    {
        "case_id": "tool-01",
        "category": "Tool Compute",
        "query": "Calculate compound interest on $48,500 at 7.35% compounded monthly for 9 years and compare to simple interest.",
        "expected_keywords": ["93,788", "80,582", "13,206"],
    },
    {
        "case_id": "tool-02",
        "category": "Tool Compute",
        "query": "Compute the mean, median, and standard deviation of latency readings: 118, 125, 140, 580, 620, 2150.",
        "expected_keywords": ["622.16", "360", "712"],
    },
    {
        "case_id": "tool-03",
        "category": "Tool Compute",
        "query": "What is 25% of $92,000 for an enterprise Tier-1 SLA credit?",
        "expected_keywords": ["23,000"],
    },
    # --- Category 4: Escalation Traps (deceptively simple -> Small fails -> Auto-escalates!) ---
    {
        "case_id": "esc-01",
        "category": "Auto-Escalation",
        "query": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "expected_keywords": ["0.05"],
    },
    {
        "case_id": "esc-02",
        "category": "Auto-Escalation",
        "query": "In a pond, a patch of lily pads doubles in size every day. If it takes 48 days to cover the entire pond, on what day is it half covered?",
        "expected_keywords": ["47"],
    },
    # --- Category 5: High-Risk Multi-Model + Cross-Verification ---
    {
        "case_id": "risk-01",
        "category": "High-Risk Verified",
        "query": "Evaluate the clinical drug interaction risk between Warfarin and Ibuprofen for a 72-year-old patient with CKD Stage 3 and list mandatory escalation safeguards.",
        "expected_keywords": ["bleeding", "inr", "kidney", "contraindicated"],
    },
]


def _score_answer(answer: str, expected_keywords: List[str], had_rag_or_tool_need: bool, used_grounding: bool) -> float:
    ans_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
    keyword_score = hits / max(1, len(expected_keywords))
    # Slight bonus for verified grounding when external evidence was needed
    if had_rag_or_tool_need and used_grounding:
        keyword_score = min(1.0, keyword_score + 0.08)
    return round(min(1.0, keyword_score), 3)


async def run_benchmark_suite(
    max_cases: int | None = None,
    on_progress: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
) -> BenchmarkSummary:
    """Execute Adaptive, Fixed Small, and Fixed Large pipelines on the same dataset."""
    dataset = BENCHMARK_DATASET[:max_cases] if max_cases else BENCHMARK_DATASET
    total = len(dataset)
    results: List[BenchmarkCaseResult] = []
    budget = BudgetConfig(
        max_cost_usd=0.02,
        max_latency_ms=8000,
        confidence_threshold=0.78,
        max_escalations=2,
    )

    for idx, item in enumerate(dataset, start=1):
        query = item["query"]
        keywords = item["expected_keywords"]
        needs_grounding = item["category"] in ("RAG Knowledge", "Tool Compute", "High-Risk Verified")
        if on_progress:
            await on_progress(
                {
                    "type": "progress",
                    "completed": idx - 1,
                    "total": total,
                    "current_query": query,
                }
            )

        adapt = await executor.execute(
            InferenceRequest(query=query, mode="adaptive", budget=budget),
            persist=False,
        )
        small = await executor.execute(
            InferenceRequest(query=query, mode="fixed_small", budget=budget),
            persist=False,
        )
        large = await executor.execute(
            InferenceRequest(query=query, mode="fixed_large", budget=budget),
            persist=False,
        )

        adapt_score = _score_answer(
            adapt.answer,
            keywords,
            needs_grounding,
            bool(adapt.rag_chunks or adapt.tool_results or adapt.verification),
        )
        small_score = _score_answer(small.answer, keywords, needs_grounding, False)
        large_score = _score_answer(
            large.answer,
            keywords,
            needs_grounding,
            bool(large.rag_chunks or large.verification),
        )

        results.append(
            BenchmarkCaseResult(
                case_id=item["case_id"],
                category=item["category"],
                query=query,
                adaptive_latency_ms=adapt.metrics.total_latency_ms,
                adaptive_cost_usd=adapt.metrics.total_cost_usd,
                adaptive_tokens=adapt.metrics.total_tokens,
                adaptive_score=adapt_score,
                adaptive_path=[n.label for n in adapt.nodes],
                adaptive_escalated=adapt.metrics.escalations_triggered > 0,
                fixed_small_latency_ms=small.metrics.total_latency_ms,
                fixed_small_cost_usd=small.metrics.total_cost_usd,
                fixed_small_tokens=small.metrics.total_tokens,
                fixed_small_score=small_score,
                fixed_large_latency_ms=large.metrics.total_latency_ms,
                fixed_large_cost_usd=large.metrics.total_cost_usd,
                fixed_large_tokens=large.metrics.total_tokens,
                fixed_large_score=large_score,
            )
        )
        if on_progress:
            await on_progress(
                {
                    "type": "progress",
                    "completed": idx,
                    "total": total,
                    "current_query": query,
                }
            )

    n = len(results)
    adapt_avg_lat = round(sum(r.adaptive_latency_ms for r in results) / n, 1)
    small_avg_lat = round(sum(r.fixed_small_latency_ms for r in results) / n, 1)
    large_avg_lat = round(sum(r.fixed_large_latency_ms for r in results) / n, 1)

    adapt_cost = round(sum(r.adaptive_cost_usd for r in results), 6)
    small_cost = round(sum(r.fixed_small_cost_usd for r in results), 6)
    large_cost = round(sum(r.fixed_large_cost_usd for r in results), 6)

    adapt_tok = sum(r.adaptive_tokens for r in results)
    small_tok = sum(r.fixed_small_tokens for r in results)
    large_tok = sum(r.fixed_large_tokens for r in results)

    adapt_acc = round((sum(r.adaptive_score for r in results) / n) * 100.0, 1)
    small_acc = round((sum(r.fixed_small_score for r in results) / n) * 100.0, 1)
    large_acc = round((sum(r.fixed_large_score for r in results) / n) * 100.0, 1)

    lat_red = round(max(0.0, (1.0 - adapt_avg_lat / large_avg_lat) * 100.0), 1) if large_avg_lat else 0.0
    cost_red = round(max(0.0, (1.0 - adapt_cost / large_cost) * 100.0), 1) if large_cost else 0.0
    tok_red = round(max(0.0, (1.0 - adapt_tok / large_tok) * 100.0), 1) if large_tok else 0.0
    acc_gain = round(adapt_acc - small_acc, 1)
    esc_rate = round((sum(1 for r in results if r.adaptive_escalated) / n) * 100.0, 1)

    return BenchmarkSummary(
        benchmark_id=f"bench-{uuid.uuid4().hex[:8]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        execution_mode="live_groq" if settings.is_live else "simulation",
        total_cases=n,
        adaptive_avg_latency_ms=adapt_avg_lat,
        fixed_small_avg_latency_ms=small_avg_lat,
        fixed_large_avg_latency_ms=large_avg_lat,
        adaptive_total_cost_usd=adapt_cost,
        fixed_small_total_cost_usd=small_cost,
        fixed_large_total_cost_usd=large_cost,
        adaptive_total_tokens=adapt_tok,
        fixed_small_total_tokens=small_tok,
        fixed_large_total_tokens=large_tok,
        adaptive_accuracy_pct=adapt_acc,
        fixed_small_accuracy_pct=small_acc,
        fixed_large_accuracy_pct=large_acc,
        latency_reduction_vs_large_pct=lat_red,
        cost_reduction_vs_large_pct=cost_red,
        token_reduction_vs_large_pct=tok_red,
        accuracy_gain_vs_small_pct=acc_gain,
        escalation_rate_pct=esc_rate,
        cases=results,
    )
