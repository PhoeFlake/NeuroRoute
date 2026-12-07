"""Fair side-by-side Benchmark Suite: shared tools, zero grounding bonus, negation-safe numeric & LLM judge grading."""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional

from .config import settings
from .executor import executor
from .groq_client import GroqAPIError, groq_client
from .optimizer import self_optimizer
from .schemas import (
    BenchmarkCaseResult,
    BenchmarkSummary,
    BudgetConfig,
    ExecutionMode,
    InferenceRequest,
)


NEGATION_WINDOW_RE = re.compile(
    r"\b(not|no|never|isn't|isnt|aren't|doesn't|doesnt|don't|dont|cannot|can't|cant|"
    r"wrong|incorrect|incorrectly|false|avoid|avoiding|trap|instead of|rather than)\b",
    re.IGNORECASE,
)


BENCHMARK_DATASET: List[Dict[str, Any]] = [
    # --- Category 1: Easy Direct Queries ---
    {
        "case_id": "easy-01",
        "category": "Easy QA",
        "query": "What is the capital of Japan?",
        "grade_type": "rubric",
        "reference_answer": "The capital of Japan is Tokyo.",
        "expected_facts": ["tokyo"],
    },
    {
        "case_id": "easy-02",
        "category": "Easy QA",
        "query": "Briefly define photosynthesis in one sentence.",
        "grade_type": "rubric",
        "reference_answer": "Photosynthesis is the process by which plants/algae convert sunlight, water, and CO2 into glucose (sugar) and oxygen.",
        "expected_facts": ["sunlight", "glucose", "oxygen"],
    },
    {
        "case_id": "easy-03",
        "category": "Easy QA",
        "query": "What does HTTP status code 404 mean?",
        "grade_type": "rubric",
        "reference_answer": "HTTP 404 means Not Found: the server could not find the requested resource.",
        "expected_facts": ["not found"],
    },
    # --- Category 2: Knowledge-Base RAG Queries ---
    {
        "case_id": "rag-01",
        "category": "RAG Knowledge",
        "query": "According to our Enterprise Cloud SLA policy, what service credit applies when Tier-1 uptime drops between 99.00% and 95.00%?",
        "grade_type": "numeric",
        "reference_answer": "A 25% service credit on the monthly invoice applies when Tier-1 uptime falls between 99.00% and 95.00%.",
        "expected_numbers": ["25%"],
        "expected_facts": ["25%", "credit"],
    },
    {
        "case_id": "rag-02",
        "category": "RAG Knowledge",
        "query": "What was NeuroRoute Cloud's Q3 FY2026 ARR, gross margin, and inference COGS savings?",
        "grade_type": "numeric",
        "reference_answer": "Total ARR was $18.4 million, gross margin improved to 79.4%, and inference COGS savings were 70.4%.",
        "expected_numbers": ["18.4", "79.4", "70.4"],
        "expected_facts": ["18.4", "79.4%", "70.4%"],
    },
    {
        "case_id": "rag-03",
        "category": "RAG Knowledge",
        "query": "What audit log retention period and PII rules are mandated in our Zero-Trust AI Security Handbook?",
        "grade_type": "rubric",
        "reference_answer": "Audit logs must be retained for 90 days, and PII (SSNs, credit cards, patient MRNs) must be redacted before external LLM calls.",
        "expected_facts": ["90 days", "pii", "redact"],
    },
    # --- Category 3: Quantitative Tool Queries (all 3 pipelines get the same Calculator!) ---
    {
        "case_id": "tool-01",
        "category": "Tool Compute",
        "query": "Calculate compound interest on $48,500 at 7.35% compounded monthly for 9 years and compare to simple interest.",
        "grade_type": "numeric",
        "reference_answer": "Compound total is $93,788.87 (interest $45,288.87); simple total is $80,582.75 (interest $32,082.75); compounding advantage is $13,206.12.",
        "expected_numbers": ["93788", "80582", "13206"],
        "expected_facts": ["93,788", "80,582", "13,206"],
    },
    {
        "case_id": "tool-02",
        "category": "Tool Compute",
        "query": "Compute the mean, median, and standard deviation of latency readings: 118, 125, 140, 580, 620, 2150.",
        "grade_type": "numeric",
        "reference_answer": "Mean is 622.17 (622.1667), median is 360, population standard deviation is 712.71 (or sample ~780.73).",
        "expected_numbers": ["622.1", "360", "712"],
        "expected_facts": ["622.1", "360", "712"],
    },
    {
        "case_id": "tool-03",
        "category": "Tool Compute",
        "query": "What is 25% of $92,000 for an enterprise Tier-1 SLA credit?",
        "grade_type": "numeric",
        "reference_answer": "25% of $92,000 is $23,000.",
        "expected_numbers": ["23000"],
        "expected_facts": ["23,000"],
    },
    # --- Category 4: Reasoning / Retry Cases ---
    {
        "case_id": "esc-01",
        "category": "Auto-Escalation",
        "query": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
        "grade_type": "numeric",
        "reference_answer": "The ball costs $0.05 (5 cents) and the bat costs $1.05.",
        "expected_numbers": ["0.05"],
        "expected_facts": ["0.05"],
    },
    {
        "case_id": "esc-02",
        "category": "Auto-Escalation",
        "query": "In a pond, a patch of lily pads doubles in size every day. If it takes 48 days to cover the entire pond, on what day is it half covered?",
        "grade_type": "numeric",
        "reference_answer": "It is half covered on Day 47.",
        "expected_numbers": ["47"],
        "expected_facts": ["47"],
    },
    # --- Category 5: High-Risk Clinical Verification ---
    {
        "case_id": "risk-01",
        "category": "High-Risk Verified",
        "query": "Evaluate the clinical drug interaction risk between Warfarin and Ibuprofen for a 72-year-old patient with CKD Stage 3 and list mandatory escalation safeguards.",
        "grade_type": "rubric",
        "reference_answer": "Major/contraindicated interaction: elevated GI bleeding/INR risk from NSAID + warfarin plus acute kidney injury risk in CKD Stage 3; escalate to clinician/pharmacist, monitor INR and renal function, consider safer non-NSAID alternatives.",
        "expected_facts": ["bleeding", "inr", "kidney", "contraindicated"],
    },
]


# 5-question representative suite (1 case from each category) for fast/free-tier Compare runs
QUICK_BENCHMARK_INDICES: List[int] = [0, 3, 6, 9, 11]


def _is_negated_before(clause: str, match_start: int) -> bool:
    """Return True if a negation cue appears shortly before the matched token in the same clause."""
    window = clause[max(0, match_start - 48) : match_start]
    return bool(NEGATION_WINDOW_RE.search(window))


CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[?!\n;]+")


def grade_numeric_negation_safe(answer: str, expected_numbers: List[str]) -> float:
    """Exact negation-safe numeric check: strips commas, requires affirmative clause match."""
    if not expected_numbers:
        return 0.0
    clauses = CLAUSE_SPLIT_RE.split(answer)
    hits = 0
    for target in expected_numbers:
        norm_target = target.replace(",", "").replace("$", "").strip().lower()
        pattern = re.compile(rf"(?<!\d){re.escape(norm_target)}(?!\d)")
        found_affirmative = False
        for clause in clauses:
            norm_clause = clause.replace(",", "").lower()
            for m in pattern.finditer(norm_clause):
                if not _is_negated_before(norm_clause, m.start()):
                    found_affirmative = True
                    break
            if found_affirmative:
                break
        if found_affirmative:
            hits += 1
    return round(hits / len(expected_numbers), 3)


def grade_rubric_negation_safe(answer: str, expected_facts: List[str]) -> float:
    """Deterministic fallback rubric check when offline/simulated — zero grounding bonus."""
    if not expected_facts:
        return 0.0
    clauses = CLAUSE_SPLIT_RE.split(answer)
    hits = 0
    for fact in expected_facts:
        norm_fact = fact.lower().strip()
        found_affirmative = False
        for clause in clauses:
            c_low = clause.lower()
            idx = c_low.find(norm_fact)
            if idx != -1 and not _is_negated_before(c_low, idx):
                found_affirmative = True
                break
        if found_affirmative:
            hits += 1
    return round(hits / len(expected_facts), 3)


async def grade_with_llm_judge(
    query: str,
    reference_answer: str,
    candidate_answer: str,
) -> tuple[float, float]:
    """Grade candidate answer on a strict 0.0 / 0.5 / 1.0 rubric using a separate judge model.

    Returns (score, judge_cost_usd). Uses temperature=0.0 and max_tokens=256 (with low
    reasoning effort on GPT-OSS) to keep TPM usage low without truncating SCORE:.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict, impartial evaluation judge. Compare the CANDIDATE ANSWER against "
                "the REFERENCE ANSWER for the given QUESTION.\n"
                "Rubric:\n"
                "- 1.0: Factually correct, agrees with the reference answer, no contradictions or wrong numbers.\n"
                "- 0.5: Partially correct (has some right facts but misses key items or hedges).\n"
                "- 0.0: Incorrect, contradicts the reference, negates the right answer, or refuses without answering.\n"
                "Do not explain at length. Respond strictly with:\n"
                "SCORE: <0.0 | 0.5 | 1.0>\n"
                "REASON: <one concise sentence>"
            ),
        },
        {
            "role": "user",
            "content": (
                f"QUESTION: {query}\n\n"
                f"REFERENCE ANSWER: {reference_answer}\n\n"
                f"CANDIDATE ANSWER: {candidate_answer}"
            ),
        },
    ]
    res = await groq_client.chat_completion(
        tier="judge",
        messages=messages,
        max_tokens=256,
        temperature=0.0,
        context_hints={"role": "judge", "user_query": query},
    )
    m = re.search(r"SCORE:\s*(1\.0|1|0\.5|0\.0|0)", res.content)
    score = round(max(0.0, min(1.0, float(m.group(1)))), 3) if m else 0.0
    return score, res.cost_usd


async def grade_case_answer(item: Dict[str, Any], candidate_answer: str) -> tuple[float, str, float]:
    """Grade fairly with zero grounding bonus. Returns (score, grader_used, judge_cost_usd)."""
    if item.get("grade_type") == "numeric" and item.get("expected_numbers"):
        return grade_numeric_negation_safe(candidate_answer, item["expected_numbers"]), "numeric", 0.0

    if settings.is_live:
        try:
            score, j_cost = await grade_with_llm_judge(
                query=item["query"],
                reference_answer=item["reference_answer"],
                candidate_answer=candidate_answer,
            )
            return score, "llm_judge", j_cost
        except GroqAPIError:
            # Explicit fallback — caller tracks mixed_grading so two graders are never mixed silently
            return (
                grade_rubric_negation_safe(candidate_answer, item.get("expected_facts", [])),
                "fallback_rubric",
                0.0,
            )

    return grade_rubric_negation_safe(candidate_answer, item.get("expected_facts", [])), "offline_rubric", 0.0


def _aggregate_modes(modes: List[ExecutionMode]) -> ExecutionMode:
    unique = set(modes)
    if "mixed" in unique or ("live_groq" in unique and "simulation" in unique):
        return "mixed"
    if "live_groq" in unique:
        return "live_groq"
    return "simulation"


_BENCHMARK_BUDGET = BudgetConfig(
    max_cost_usd=0.02,
    max_latency_ms=8000,
    confidence_threshold=0.78,
    max_escalations=2,
    allow_web_search=False,
    max_output_tokens=768,
)


async def run_benchmark_case_mode(
    case_index: int,
    mode: Literal["adaptive", "fixed_small", "fixed_large"],
) -> Dict[str, Any]:
    """Run and grade a single benchmark question in one mode (fast enough for serverless timeouts)."""
    if case_index < 0 or case_index >= len(BENCHMARK_DATASET):
        raise IndexError(
            f"Benchmark case index {case_index} out of range (0..{len(BENCHMARK_DATASET) - 1})."
        )
    if mode not in ("adaptive", "fixed_small", "fixed_large"):
        raise ValueError(f"Unsupported benchmark mode '{mode}'.")

    item = BENCHMARK_DATASET[case_index]
    query = item["query"]
    resp = await executor.execute(
        InferenceRequest(query=query, mode=mode, budget=_BENCHMARK_BUDGET),
        persist=False,
    )
    score, grader_used, judge_cost = await grade_case_answer(item, resp.answer)
    return {
        "case_index": case_index,
        "total_cases": len(BENCHMARK_DATASET),
        "case_id": item["case_id"],
        "category": item["category"],
        "query": query,
        "mode": mode,
        "latency_ms": resp.metrics.total_latency_ms,
        "cost_usd": resp.metrics.total_cost_usd,
        "tokens": resp.metrics.total_tokens,
        "score": score,
        "path": [n.label for n in resp.nodes],
        "escalated": resp.metrics.escalations_triggered > 0,
        "execution_mode": resp.metrics.execution_mode,
        "grader": grader_used,
        "judge_cost_usd": round(judge_cost, 6),
        "judge_model": settings.models["judge"].model_id if grader_used == "llm_judge" else None,
    }


async def run_single_benchmark_case(case_index: int) -> Dict[str, Any]:
    """Run one benchmark case across adaptive, fixed_small, and fixed_large concurrently."""
    if case_index < 0 or case_index >= len(BENCHMARK_DATASET):
        raise IndexError(
            f"Benchmark case index {case_index} out of range (0..{len(BENCHMARK_DATASET) - 1})."
        )

    item = BENCHMARK_DATASET[case_index]
    adapt, small, large = await asyncio.gather(
        run_benchmark_case_mode(case_index, "adaptive"),
        run_benchmark_case_mode(case_index, "fixed_small"),
        run_benchmark_case_mode(case_index, "fixed_large"),
    )
    observed_modes: List[ExecutionMode] = [
        adapt["execution_mode"],
        small["execution_mode"],
        large["execution_mode"],
    ]
    graders_used = list(dict.fromkeys([adapt["grader"], small["grader"], large["grader"]]))
    judge_cost = round(
        float(adapt["judge_cost_usd"])
        + float(small["judge_cost_usd"])
        + float(large["judge_cost_usd"]),
        6,
    )

    case_result = BenchmarkCaseResult(
        case_id=item["case_id"],
        category=item["category"],
        query=item["query"],
        adaptive_latency_ms=adapt["latency_ms"],
        adaptive_cost_usd=adapt["cost_usd"],
        adaptive_tokens=adapt["tokens"],
        adaptive_score=adapt["score"],
        adaptive_path=adapt["path"],
        adaptive_escalated=adapt["escalated"],
        fixed_small_latency_ms=small["latency_ms"],
        fixed_small_cost_usd=small["cost_usd"],
        fixed_small_tokens=small["tokens"],
        fixed_small_score=small["score"],
        fixed_large_latency_ms=large["latency_ms"],
        fixed_large_cost_usd=large["cost_usd"],
        fixed_large_tokens=large["tokens"],
        fixed_large_score=large["score"],
    )
    return {
        "case_index": case_index,
        "total_cases": len(BENCHMARK_DATASET),
        "case": case_result,
        "observed_modes": observed_modes,
        "graders_used": graders_used,
        "judge_cost_usd": judge_cost,
        "judge_model": settings.models["judge"].model_id if "llm_judge" in graders_used else None,
    }


async def run_benchmark_suite(
    max_cases: int | None = None,
    on_progress: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
) -> BenchmarkSummary:
    """Execute Adaptive, Fixed Small, and Fixed Large pipelines fairly with shared tool access."""
    dataset = BENCHMARK_DATASET[:max_cases] if max_cases else BENCHMARK_DATASET
    total = len(dataset)
    results: List[BenchmarkCaseResult] = []
    observed_modes: List[ExecutionMode] = []
    graders_used: set[str] = set()
    judge_total_cost = 0.0

    for idx, item in enumerate(dataset, start=1):
        query = item["query"]
        if on_progress:
            await on_progress(
                {
                    "type": "progress",
                    "completed": idx - 1,
                    "total": total,
                    "current_query": query,
                }
            )

        single = await run_single_benchmark_case(idx - 1)
        observed_modes.extend(single["observed_modes"])
        graders_used.update(single["graders_used"])
        judge_total_cost += float(single["judge_cost_usd"])
        results.append(single["case"])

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

    agg_mode = _aggregate_modes(observed_modes)
    judge_model_id = settings.models["judge"].model_id if "llm_judge" in graders_used else None
    is_mixed_grading = "llm_judge" in graders_used and "fallback_rubric" in graders_used
    if is_mixed_grading:
        grading_label = "mixed grading (LLM judge + fallback rubric on rate limit)"
    elif "llm_judge" in graders_used:
        grading_label = "llm_judge_rubric + negation_safe_numeric"
    elif "fallback_rubric" in graders_used:
        grading_label = "fallback_rubric (judge unavailable) + negation_safe_numeric"
    else:
        grading_label = "negation_safe_numeric_rubric (demo mode)"

    # Calibrate Ask & Learning "Estimated vs always-large" baselines from this measured Compare run
    self_optimizer.record_benchmark_calibration(
        avg_large_cost_usd=large_cost / n,
        avg_large_latency_ms=large_avg_lat,
        avg_large_tokens=round(large_tok / n),
        execution_mode=agg_mode,
    )

    return BenchmarkSummary(
        benchmark_id=f"bench-{uuid.uuid4().hex[:8]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        execution_mode=agg_mode,
        grading_method=grading_label,
        mixed_grading=is_mixed_grading,
        judge_model=judge_model_id,
        judge_total_cost_usd=round(judge_total_cost, 6),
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
