"""Phase 2 Held-Out Evaluation Harness for NeuroRoute.

Reads a locked external YAML/JSON question file (kept outside the workspace so the agent
never sees the test split), evaluates all 4 setups (always_small, always_medium, always_large,
adaptive) with optional repeats to compute the cheapest-sufficient-tier oracle, and prints
AGGREGATE metrics only.

Usage:
    cd backend
    .venv/bin/python eval_harness.py \
        --dataset ~/private_eval/test_30.yaml \
        --docs-dir ~/private_eval/test_docs \
        --clear-sample-docs \
        --repeats 3 \
        --export-spotcheck ~/private_eval/spotcheck_20.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from app.benchmark import (
    CLAUSE_SPLIT_RE,
    _is_negated_before,
    grade_rubric_negation_safe,
    grade_with_llm_judge,
)
from app.config import settings
from app.executor import executor
from app.groq_client import GroqAPIError
from app.optimizer import self_optimizer
from app.rag_store import rag_store
from app.schemas import BudgetConfig, InferenceRequest, PipelineMode

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (k - f) * (s[c] - s[f]), 1)


def grade_numeric_tolerance(answer: str, gold: Any, tolerance: float = 0.01) -> float:
    """Negation-safe numeric matcher with tolerance."""
    try:
        target = float(str(gold).replace(",", "").replace("$", "").replace("%", "").strip())
    except ValueError:
        return 0.0

    clauses = CLAUSE_SPLIT_RE.split(answer)
    for clause in clauses:
        for m in NUM_RE.finditer(clause):
            if _is_negated_before(clause.lower(), m.start()):
                continue
            try:
                val = float(m.group(0).replace(",", ""))
            except ValueError:
                continue
            if abs(val - target) <= tolerance:
                return 1.0
    return 0.0


async def grade_eval_item(
    item: Dict[str, Any],
    answer: str,
) -> tuple[float, str, float]:
    """Grade one response according to its declared grading type: numeric | contains | rubric."""
    grading = str(item.get("grading", "rubric")).strip().lower()
    gold = item.get("gold", "")
    tolerance = float(item.get("tolerance", 0.01))

    if grading == "numeric":
        return grade_numeric_tolerance(answer, gold, tolerance=tolerance), "numeric", 0.0

    if grading == "contains":
        targets = gold if isinstance(gold, list) else [str(gold)]
        return grade_rubric_negation_safe(answer, [str(t) for t in targets]), "contains", 0.0

    # Rubric grading via separate LLM judge (qwen/qwen3-32b at temp=0, max_tokens=512)
    if settings.is_live:
        try:
            score, j_cost = await grade_with_llm_judge(
                query=str(item["question"]),
                reference_answer=str(gold),
                candidate_answer=answer,
            )
            return score, "llm_judge", j_cost
        except GroqAPIError:
            terms = [w for w in re.findall(r"[a-zA-Z0-9]{4,}", str(gold))[:6]]
            return grade_rubric_negation_safe(answer, terms), "fallback_rubric", 0.0

    terms = [w for w in re.findall(r"[a-zA-Z0-9]{4,}", str(gold))[:6]]
    return grade_rubric_negation_safe(answer, terms), "offline_rubric", 0.0


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(raw)
    else:
        data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Dataset must be a list of question objects.")
    return data


def load_test_docs(docs_dir: Path, clear_sample_docs: bool) -> int:
    if clear_sample_docs:
        for doc_id in list(rag_store.docs.keys()):
            rag_store.delete_document(doc_id)
    count = 0
    for f in sorted(docs_dir.iterdir()):
        if not f.is_file():
            continue
        if f.suffix.lower() == ".pdf":
            rag_store.add_pdf_bytes(f.name, f.read_bytes(), category="Eval Doc")
            count += 1
        elif f.suffix.lower() in (".txt", ".md"):
            rag_store.add_document(
                title=f.stem,
                category="Eval Doc",
                content=f.read_text(encoding="utf-8", errors="ignore"),
                doc_id=f.stem,
            )
            count += 1
    return count


async def run_evaluation(
    dataset_path: Path,
    docs_dir: Optional[Path],
    clear_sample_docs: bool,
    repeats: int,
    allow_web_search: bool,
    export_spotcheck: Optional[Path],
    spotcheck_count: int,
    calibrate_baseline: bool,
) -> None:
    items = load_dataset(dataset_path)
    if docs_dir:
        loaded = load_test_docs(docs_dir, clear_sample_docs=clear_sample_docs)
        print(f"Loaded {loaded} evaluation document(s) from {docs_dir}")

    setups: List[tuple[str, PipelineMode]] = [
        ("always_small", "fixed_small"),
        ("always_medium", "fixed_medium"),
        ("always_large", "fixed_large"),
        ("adaptive", "adaptive"),
    ]
    budget = BudgetConfig(
        max_cost_usd=0.05,
        max_latency_ms=15000,
        confidence_threshold=0.78,
        max_escalations=2,
        allow_web_search=allow_web_search,
    )

    stats: Dict[str, Dict[str, Any]] = {
        name: {
            "scores": [],
            "costs": [],
            "latencies": [],
            "escalated": 0,
            "modes": set(),
            "graders": set(),
            "judge_cost": 0.0,
        }
        for name, _ in setups
    }
    per_question_pass: Dict[str, Dict[str, float]] = {}
    per_question_adaptive_tier: Dict[str, str] = {}
    spotcheck_pool: List[Dict[str, Any]] = []

    for item in items:
        qid = str(item["id"])
        per_question_pass[qid] = {}
        for setup_name, mode in setups:
            rep_scores: List[float] = []
            for rep in range(repeats):
                resp = await executor.execute(
                    InferenceRequest(query=str(item["question"]), mode=mode, budget=budget),
                    persist=False,
                )
                score, grader, j_cost = await grade_eval_item(item, resp.answer)
                rep_scores.append(score)
                s = stats[setup_name]
                s["scores"].append(score)
                s["costs"].append(resp.metrics.total_cost_usd)
                s["latencies"].append(resp.metrics.total_latency_ms)
                s["modes"].add(resp.metrics.execution_mode)
                s["graders"].add(grader)
                s["judge_cost"] += j_cost
                if resp.metrics.escalations_triggered > 0:
                    s["escalated"] += 1
                if setup_name == "adaptive" and rep == 0:
                    llm_nodes = [n for n in resp.nodes if n.node_type == "llm"]
                    per_question_adaptive_tier[qid] = (
                        llm_nodes[-1].tier if llm_nodes else resp.complexity.estimated_tier
                    )
                if rep == 0:
                    spotcheck_pool.append(
                        {
                            "id": qid,
                            "category": item.get("category"),
                            "setup": setup_name,
                            "question": item["question"],
                            "gold": item["gold"],
                            "answer": resp.answer,
                            "auto_score": score,
                            "grader": grader,
                            "human_score": None,
                        }
                    )
            per_question_pass[qid][setup_name] = statistics.mean(rep_scores)

    # Compute Oracle: cheapest tier with mean score >= 0.8 across repeats
    tier_rank = {"small": 0, "medium": 1, "large": 2}
    oracle_exact = 0
    under_routed = 0
    over_routed = 0
    oracle_total = 0

    for qid, scores_by_setup in per_question_pass.items():
        if scores_by_setup.get("always_small", 0.0) >= 0.8:
            oracle = "small"
        elif scores_by_setup.get("always_medium", 0.0) >= 0.8:
            oracle = "medium"
        elif scores_by_setup.get("always_large", 0.0) >= 0.8:
            oracle = "large"
        else:
            continue
        oracle_total += 1
        chosen = per_question_adaptive_tier.get(qid, "small")
        if tier_rank.get(chosen, 0) == tier_rank[oracle]:
            oracle_exact += 1
        elif tier_rank.get(chosen, 0) < tier_rank[oracle]:
            under_routed += 1
        else:
            over_routed += 1

    # Print AGGREGATE report ONLY (never leaks test questions/answers to stdout)
    n_questions = len(items)
    print("\n================ NEUROROUTE HELD-OUT EVALUATION REPORT ================")
    print(f"Questions: {n_questions} | Repeats/setup: {repeats} | Live Groq: {settings.is_live}")
    if n_questions <= 35:
        print("Note: With ~30 questions, differences under ~10 points are within sample noise.")
    print("-" * 71)
    print(
        f"{'Setup':<15} {'Accuracy':<18} {'Avg Cost':<12} {'Total Cost':<12} {'p50 ms':<9} {'p95 ms':<9} {'Esc %'}"
    )
    print("-" * 71)

    for setup_name, _ in setups:
        s = stats[setup_name]
        total_evals = len(s["scores"])
        passed_eq = round(sum(s["scores"]))
        acc_pct = (sum(s["scores"]) / total_evals) * 100.0 if total_evals else 0.0
        total_cost = sum(s["costs"])
        avg_cost = total_cost / total_evals if total_evals else 0.0
        p50 = percentile(s["latencies"], 50)
        p95 = percentile(s["latencies"], 95)
        esc_pct = (s["escalated"] / total_evals) * 100.0 if total_evals else 0.0
        mixed = "llm_judge" in s["graders"] and "fallback_rubric" in s["graders"]
        flag = " [MIXED GRADING]" if mixed else ""
        print(
            f"{setup_name:<15} {passed_eq:>2}/{total_evals:<2} ({acc_pct:>5.1f}%)   "
            f"${avg_cost:<10.5f} ${total_cost:<10.5f} {p50:<9.1f} {p95:<9.1f} {esc_pct:>4.1f}%{flag}"
        )

    print("-" * 71)
    if oracle_total > 0:
        print(
            f"Oracle routing (N={oracle_total} solvable): "
            f"Exact cheapest={oracle_exact}/{oracle_total} ({oracle_exact/oracle_total*100:.1f}%) | "
            f"Under-routed={under_routed}/{oracle_total} | Over-routed={over_routed}/{oracle_total}"
        )

    adapt_cost_total = sum(stats["adaptive"]["costs"])
    large_cost_total = sum(stats["always_large"]["costs"])
    if large_cost_total > 0:
        saved = (1.0 - adapt_cost_total / large_cost_total) * 100.0
        print(f"Adaptive cost vs always_large: {saved:.1f}% saved (${adapt_cost_total:.5f} vs ${large_cost_total:.5f})")

    total_judge_cost = sum(s["judge_cost"] for s in stats.values())
    if total_judge_cost > 0:
        print(f"Separate Judge ({settings.models['judge'].model_id}) total cost (incl. reasoning tokens): ${total_judge_cost:.5f}")

    if calibrate_baseline and stats["always_large"]["costs"]:
        avg_lg_cost = sum(stats["always_large"]["costs"]) / len(stats["always_large"]["costs"])
        avg_lg_lat = statistics.mean(stats["always_large"]["latencies"])
        self_optimizer.record_benchmark_calibration(
            avg_large_cost_usd=avg_lg_cost,
            avg_large_latency_ms=avg_lg_lat,
            avg_large_tokens=0,
            execution_mode="live_groq" if settings.is_live else "simulation",
        )
        print("Updated Ask/Learning baseline calibration from this evaluation run.")

    if export_spotcheck:
        random.seed(42)
        sample = random.sample(spotcheck_pool, min(spotcheck_count, len(spotcheck_pool)))
        export_spotcheck.write_text(json.dumps(sample, indent=2), encoding="utf-8")
        print(f"Exported {len(sample)} spot-check items for manual grading to {export_spotcheck}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroRoute Phase 2 Held-Out Evaluation Harness")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to YAML/JSON question file")
    parser.add_argument("--docs-dir", type=Path, default=None, help="Directory of eval-only documents")
    parser.add_argument("--clear-sample-docs", action="store_true", help="Remove built-in sample docs first")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per setup per question")
    parser.add_argument("--allow-web-search", action="store_true", help="Enable Online Web RAG during eval")
    parser.add_argument("--export-spotcheck", type=Path, default=None, help="Export sample for human vs judge check")
    parser.add_argument("--spotcheck-count", type=int, default=20, help="Number of items to sample for spot-check")
    parser.add_argument("--calibrate", action="store_true", help="Save measured always_large baseline to SQLite")
    args = parser.parse_args()
    asyncio.run(
        run_evaluation(
            dataset_path=args.dataset,
            docs_dir=args.docs_dir,
            clear_sample_docs=args.clear_sample_docs,
            repeats=args.repeats,
            allow_web_search=args.allow_web_search,
            export_spotcheck=args.export_spotcheck,
            spotcheck_count=args.spotcheck_count,
            calibrate_baseline=args.calibrate,
        )
    )


if __name__ == "__main__":
    main()
