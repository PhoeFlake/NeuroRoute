"""Hardened Phase 2 Held-Out Evaluation Harness for NeuroRoute.

Guarantees:
1. Optimizer is frozen and redirected to an isolated temporary SQLite DB (main telemetry untouched).
2. Enforces explicit `split: dev | test` metadata; refuses `--calibrate` on `test` / `locked-test`.
3. Web search is OFF by default; `--web` enables equal access across all 4 setups.
4. Oracle correctness requires >= 2 of 3 repeats (or majority) and reports unsolved count.
5. Failed/rate-limited calls count as failures (score=0.0), with atomic checkpoint/resume and `--pace`.
6. Prints aggregate counts and `completed X of Y` ONLY—never prints question text or gold answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
VALID_SPLITS = {"dev", "test", "locked-test"}

ALL_EVAL_SETUPS: List[Tuple[str, PipelineMode]] = [
    ("always_small", "fixed_small"),
    ("always_medium", "fixed_medium"),
    ("always_large", "fixed_large"),
    ("adaptive", "adaptive"),
    ("orchestrated_auto", "orchestrated_auto"),
    ("orchestrated_forced", "orchestrated_forced"),
]


def resolve_eval_setups(selected: Optional[List[str]] = None) -> List[Tuple[str, PipelineMode]]:
    """Return validated (setup_name, mode) pairs; defaults to all 6 setups."""
    if not selected:
        return list(ALL_EVAL_SETUPS)
    by_name = dict(ALL_EVAL_SETUPS)
    resolved: List[Tuple[str, PipelineMode]] = []
    for name in selected:
        key = name.strip().lower()
        if not key:
            continue
        if key not in by_name:
            raise ValueError(
                f"Unknown setup '{name}'. Valid setups: {', '.join(by_name.keys())}"
            )
        if (key, by_name[key]) not in resolved:
            resolved.append((key, by_name[key]))
    if not resolved:
        raise ValueError("At least one valid setup must be selected.")
    return resolved


def normalize_split(raw_split: Optional[str]) -> str:
    val = (raw_split or "").strip().lower()
    if val not in VALID_SPLITS:
        raise ValueError(
            "Dataset must declare `split: dev` or `split: test` "
            "(either at top level `{split: dev, questions: [...]}` or on every question item)."
        )
    return "test" if val in ("test", "locked-test") else "dev"


def validate_split_and_calibration(split_value: str, calibrate: bool) -> str:
    """Enforce split validity and refuse --calibrate on locked test splits."""
    norm = normalize_split(split_value)
    if calibrate and norm == "test":
        raise ValueError(
            "Refusing to run --calibrate on a locked test split. Run --calibrate on split: dev only."
        )
    return norm


def load_dataset(path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """Load YAML/JSON dataset and extract validated split (`dev` or `test`) + question list."""
    raw = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw) if path.suffix.lower() in (".yaml", ".yml") else json.loads(raw)

    if isinstance(data, dict):
        split_val = normalize_split(str(data.get("split", "")))
        items = data.get("questions") or data.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError("Dataset mapping must contain a non-empty `questions` list.")
        return split_val, items

    if isinstance(data, list) and data:
        splits = {normalize_split(str(item.get("split", ""))) for item in data}
        if len(splits) != 1:
            raise ValueError("All items in a dataset file must belong to the same split (dev or test).")
        return next(iter(splits)), data

    raise ValueError("Dataset must be a non-empty list or `{split: dev|test, questions: [...]}`.")


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (k - f) * (s[c] - s[f]), 1)


def is_solved_by_repeats(rep_scores: List[float], repeats: int) -> bool:
    """Oracle rule: solved if correct (>= 0.8) in at least 2 of 3 repeats (or ceil(2/3) for other N)."""
    if not rep_scores:
        return False
    required = 2 if repeats == 3 else max(1, math.ceil((2 * repeats) / 3))
    passes = sum(1 for sc in rep_scores if sc >= 0.8)
    return passes >= required


def determine_oracle_tier(
    per_setup_rep_scores: Dict[str, List[float]],
    repeats: int,
) -> Optional[str]:
    """Return cheapest tier solving the question in >= 2 of 3 repeats, or None if unsolved."""
    if is_solved_by_repeats(per_setup_rep_scores.get("always_small", []), repeats):
        return "small"
    if is_solved_by_repeats(per_setup_rep_scores.get("always_medium", []), repeats):
        return "medium"
    if is_solved_by_repeats(per_setup_rep_scores.get("always_large", []), repeats):
        return "large"
    return None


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


async def grade_eval_item(item: Dict[str, Any], answer: str) -> Tuple[float, str, float]:
    """Grade one response according to its declared grading type: numeric | contains | rubric."""
    grading = str(item.get("grading", "rubric")).strip().lower()
    gold = item.get("gold", "")
    tolerance = float(item.get("tolerance", 0.01))

    if grading == "numeric":
        return grade_numeric_tolerance(answer, gold, tolerance=tolerance), "numeric", 0.0

    if grading == "contains":
        targets = gold if isinstance(gold, list) else [str(gold)]
        return grade_rubric_negation_safe(answer, [str(t) for t in targets]), "contains", 0.0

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


def load_test_docs(docs_dir: Path, clear_sample_docs: bool) -> int:
    if clear_sample_docs:
        for doc_id in list(rag_store.docs.keys()):
            rag_store.delete_document(doc_id, persist=False)
    count = 0
    for f in sorted(docs_dir.iterdir()):
        if not f.is_file():
            continue
        if f.suffix.lower() == ".pdf":
            rag_store.add_pdf_bytes(f.name, f.read_bytes(), category="Eval Doc", persist=False)
            count += 1
        elif f.suffix.lower() in (".txt", ".md"):
            rag_store.add_document(
                title=f.stem,
                category="Eval Doc",
                content=f.read_text(encoding="utf-8", errors="ignore"),
                doc_id=f.stem,
                persist=False,
            )
            count += 1
    return count


def load_checkpoint(path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if not path or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_checkpoint_atomic(path: Optional[Path], records: Dict[str, Dict[str, Any]]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(records, indent=2), encoding="utf-8")
    tmp.replace(path)


async def run_evaluation(
    dataset_path: Path,
    docs_dir: Optional[Path],
    clear_sample_docs: bool,
    repeats: int,
    enable_web: bool,
    pace_seconds: float,
    checkpoint_path: Optional[Path],
    export_spotcheck: Optional[Path],
    spotcheck_count: int,
    calibrate_baseline: bool,
    selected_setups: Optional[List[str]] = None,
) -> Dict[str, Any]:
    split, items = load_dataset(dataset_path)
    validate_split_and_calibration(split, calibrate_baseline)
    setups = resolve_eval_setups(selected_setups)

    # Freeze optimizer and isolate DB so main telemetry/thresholds are 100% untouched
    original_db_path = self_optimizer.db_path
    original_frozen = self_optimizer.frozen
    try:
        with tempfile.TemporaryDirectory(prefix="neuroroute_eval_db_") as tmpdir:
            eval_db = Path(tmpdir) / "eval_isolated.db"
            self_optimizer.use_isolated_db(eval_db)
            self_optimizer.frozen = True

            if docs_dir:
                loaded = load_test_docs(docs_dir, clear_sample_docs=clear_sample_docs)
                print(f"Loaded {loaded} evaluation document(s).")

            budget = BudgetConfig(
                max_cost_usd=0.05,
                max_latency_ms=15000,
                confidence_threshold=0.78,
                max_escalations=2,
                allow_web_search=enable_web,
            )

            records = load_checkpoint(checkpoint_path)
            total_runs = len(items) * len(setups) * repeats
            completed_runs = sum(
                1
                for item in items
                for setup_name, _ in setups
                for rep in range(repeats)
                if f"{item['id']}::{setup_name}::{rep}" in records
            )
            if completed_runs > 0:
                print(f"Resuming from checkpoint: {completed_runs} of {total_runs} already completed.")

            spotcheck_pool: List[Dict[str, Any]] = []

            for item in items:
                qid = str(item["id"])
                for setup_name, mode in setups:
                    for rep in range(repeats):
                        key = f"{qid}::{setup_name}::{rep}"
                        if key in records:
                            rec = records[key]
                        else:
                            try:
                                resp = await executor.execute(
                                    InferenceRequest(
                                        query=str(item["question"]), mode=mode, budget=budget
                                    ),
                                    persist=False,
                                )
                                score, grader, j_cost = await grade_eval_item(item, resp.answer)
                                llm_nodes = [
                                    n
                                    for n in resp.nodes
                                    if n.node_type in ("llm", "synthesizer", "worker") and n.model_id
                                ]
                                final_tier = (
                                    llm_nodes[-1].tier
                                    if llm_nodes
                                    else resp.complexity.estimated_tier
                                )
                                orch = resp.orchestration or {}
                                critic_info = orch.get("critic") or {}
                                rec = {
                                    "score": score,
                                    "cost_usd": resp.metrics.total_cost_usd,
                                    "latency_ms": resp.metrics.total_latency_ms,
                                    "escalated": resp.metrics.escalations_triggered > 0,
                                    "failed": False,
                                    "execution_mode": resp.metrics.execution_mode,
                                    "grader": grader,
                                    "judge_cost_usd": j_cost,
                                    "final_tier": final_tier,
                                    "orch_triggered": bool(orch.get("triggered")),
                                    "orch_fallback": bool(orch.get("fell_back_to_adaptive")),
                                    "critic_triggered": bool(critic_info.get("triggered")),
                                    "critic_helped": critic_info.get("revision_helped") is True,
                                    "answer": resp.answer if export_spotcheck and rep == 0 else None,
                                }
                            except (GroqAPIError, Exception):
                                # Failed or rate-limited calls count strictly as failures
                                rec = {
                                    "score": 0.0,
                                    "cost_usd": 0.0,
                                    "latency_ms": 0.0,
                                    "escalated": False,
                                    "failed": True,
                                    "execution_mode": "error",
                                    "grader": "failed_call",
                                    "judge_cost_usd": 0.0,
                                    "final_tier": "failed",
                                    "orch_triggered": False,
                                    "orch_fallback": False,
                                    "critic_triggered": False,
                                    "critic_helped": False,
                                    "answer": None,
                                }

                            records[key] = rec
                            save_checkpoint_atomic(checkpoint_path, records)
                            completed_runs += 1
                            print(f"completed {completed_runs} of {total_runs}", flush=True)

                            if pace_seconds > 0 and completed_runs < total_runs:
                                await asyncio.sleep(pace_seconds)

                        if export_spotcheck and rep == 0 and not rec.get("failed"):
                            spotcheck_pool.append(
                                {
                                    "id": qid,
                                    "category": item.get("category"),
                                    "setup": setup_name,
                                    "question": item["question"],
                                    "gold": item["gold"],
                                    "answer": rec.get("answer"),
                                    "auto_score": rec["score"],
                                    "grader": rec["grader"],
                                    "human_score": None,
                                }
                            )

            # Aggregate metrics ONLY (never print question text or gold answers)
            stats: Dict[str, Dict[str, Any]] = {
                name: {
                    "scores": [],
                    "costs": [],
                    "latencies": [],
                    "escalated": 0,
                    "failed": 0,
                    "graders": set(),
                    "judge_cost": 0.0,
                    "orch_triggered": 0,
                    "orch_fallback": 0,
                    "critic_triggered": 0,
                    "critic_helped": 0,
                }
                for name, _ in setups
            }
            per_q_scores: Dict[str, Dict[str, List[float]]] = {
                str(item["id"]): {name: [] for name, _ in setups} for item in items
            }
            per_q_adaptive_tier: Dict[str, str] = {}

            for item in items:
                qid = str(item["id"])
                for setup_name, _ in setups:
                    for rep in range(repeats):
                        rec = records[f"{qid}::{setup_name}::{rep}"]
                        s = stats[setup_name]
                        s["scores"].append(float(rec["score"]))
                        s["costs"].append(float(rec["cost_usd"]))
                        if not rec["failed"]:
                            s["latencies"].append(float(rec["latency_ms"]))
                        else:
                            s["failed"] += 1
                        if rec["escalated"]:
                            s["escalated"] += 1
                        if rec.get("orch_triggered"):
                            s["orch_triggered"] += 1
                        if rec.get("orch_fallback"):
                            s["orch_fallback"] += 1
                        if rec.get("critic_triggered"):
                            s["critic_triggered"] += 1
                        if rec.get("critic_helped"):
                            s["critic_helped"] += 1
                        s["graders"].add(str(rec["grader"]))
                        s["judge_cost"] += float(rec.get("judge_cost_usd", 0.0))
                        per_q_scores[qid][setup_name].append(float(rec["score"]))
                        if setup_name == "adaptive" and rep == 0:
                            per_q_adaptive_tier[qid] = str(rec.get("final_tier", "small"))

            tier_rank = {"small": 0, "medium": 1, "large": 2}
            oracle_exact = 0
            under_routed = 0
            over_routed = 0
            oracle_solvable = 0
            unsolved_count = 0

            has_oracle_setups = all(
                k in stats for k in ("always_small", "always_medium", "always_large")
            )
            if has_oracle_setups:
                for qid, scores_by_setup in per_q_scores.items():
                    oracle = determine_oracle_tier(scores_by_setup, repeats)
                    if oracle is None:
                        unsolved_count += 1
                        continue
                    oracle_solvable += 1
                    chosen = per_q_adaptive_tier.get(qid, "small")
                    if chosen not in tier_rank:
                        under_routed += 1
                    elif tier_rank[chosen] == tier_rank[oracle]:
                        oracle_exact += 1
                    elif tier_rank[chosen] < tier_rank[oracle]:
                        under_routed += 1
                    else:
                        over_routed += 1

            n_q = len(items)
            print("\n================ NEUROROUTE HELD-OUT EVALUATION REPORT ================")
            print(
                f"Split: {split} | Questions: {n_q} | Repeats: {repeats} | "
                f"Web RAG: {'on' if enable_web else 'off'} | Live Groq: {settings.is_live}"
            )
            if n_q <= 35:
                print("Note: With ~30 questions, differences under ~10 points are within sample noise.")
            print("-" * 86)
            print(
                f"{'Setup':<20} {'Accuracy':<17} {'Avg Cost':<11} {'Total Cost':<11} "
                f"{'p50 ms':<8} {'p95 ms':<8} {'Esc %':<7} {'Fail'}"
            )
            print("-" * 86)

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
                    f"{setup_name:<20} {passed_eq:>2}/{total_evals:<2} ({acc_pct:>5.1f}%)  "
                    f"${avg_cost:<9.5f} ${total_cost:<9.5f} {p50:<8.1f} {p95:<8.1f} "
                    f"{esc_pct:>5.1f}%  {s['failed']}{flag}"
                )

            print("-" * 86)
            for orch_name in ("orchestrated_auto", "orchestrated_forced"):
                if orch_name in stats:
                    os_ = stats[orch_name]
                    tot = max(1, len(os_["scores"]))
                    print(
                        f"{orch_name}: triggered={os_['orch_triggered']}/{tot} | "
                        f"planner_fallbacks={os_['orch_fallback']}/{tot} | "
                        f"critic_ran={os_['critic_triggered']}/{tot} | "
                        f"critic_helped={os_['critic_helped']}"
                    )

            if has_oracle_setups:
                print(
                    f"Oracle (>=2 of 3 repeats): Solvable={oracle_solvable}/{n_q} | "
                    f"Unsolved by any tier={unsolved_count}/{n_q}"
                )
                if oracle_solvable > 0 and "adaptive" in stats:
                    print(
                        f"Routing vs Oracle: Exact cheapest={oracle_exact}/{oracle_solvable} "
                        f"({oracle_exact/oracle_solvable*100:.1f}%) | "
                        f"Under-routed={under_routed}/{oracle_solvable} | "
                        f"Over-routed={over_routed}/{oracle_solvable}"
                    )

            if "adaptive" in stats and "always_large" in stats:
                adapt_cost = sum(stats["adaptive"]["costs"])
                large_cost = sum(stats["always_large"]["costs"])
                if large_cost > 0:
                    saved = (1.0 - adapt_cost / large_cost) * 100.0
                    print(
                        f"Adaptive cost vs always_large: {saved:.1f}% saved "
                        f"(${adapt_cost:.5f} vs ${large_cost:.5f})"
                    )

            total_judge_cost = sum(s["judge_cost"] for s in stats.values())
            if total_judge_cost > 0:
                print(
                    f"Separate Judge ({settings.models['judge'].model_id}) total cost "
                    f"(incl. reasoning tokens): ${total_judge_cost:.5f}"
                )

            # Only allow --calibrate on split: dev (enforced above) and write to the main DB cleanly
            if calibrate_baseline and split == "dev" and "always_large" in stats and stats["always_large"]["costs"]:
                self_optimizer.frozen = False
                self_optimizer.use_isolated_db(original_db_path)
                avg_lg_cost = sum(stats["always_large"]["costs"]) / len(stats["always_large"]["costs"])
                avg_lg_lat = (
                    statistics.mean(stats["always_large"]["latencies"])
                    if stats["always_large"]["latencies"]
                    else 0.0
                )
                self_optimizer.record_benchmark_calibration(
                    avg_large_cost_usd=avg_lg_cost,
                    avg_large_latency_ms=avg_lg_lat,
                    avg_large_tokens=0,
                    execution_mode="live_groq" if settings.is_live else "simulation",
                )
                print("Updated baseline calibration in main DB from split: dev.")

            if export_spotcheck:
                random.seed(42)
                sample = random.sample(spotcheck_pool, min(spotcheck_count, len(spotcheck_pool)))
                export_spotcheck.write_text(json.dumps(sample, indent=2), encoding="utf-8")
                print(f"Exported {len(sample)} spot-check items to {export_spotcheck}")

            return {
                "split": split,
                "setups": [name for name, _ in setups],
                "stats": {
                    k: {
                        "runs": len(v["scores"]),
                        "total_cost_usd": round(sum(v["costs"]), 6),
                        "failed": v["failed"],
                        "orch_triggered": v["orch_triggered"],
                        "orch_fallback": v["orch_fallback"],
                        "critic_triggered": v["critic_triggered"],
                        "critic_helped": v["critic_helped"],
                    }
                    for k, v in stats.items()
                },
            }
    finally:
        self_optimizer.frozen = original_frozen
        self_optimizer.use_isolated_db(original_db_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroRoute Hardened Phase 2 Evaluation Harness")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to YAML/JSON question file")
    parser.add_argument("--docs-dir", type=Path, default=None, help="Directory of eval-only documents")
    parser.add_argument("--clear-sample-docs", action="store_true", help="Remove built-in sample docs first")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per setup per question")
    parser.add_argument(
        "--setups",
        type=str,
        default="",
        help=(
            "Comma-separated setups to run (default: all 6: "
            "always_small,always_medium,always_large,adaptive,orchestrated_auto,orchestrated_forced)"
        ),
    )
    parser.add_argument("--web", action="store_true", help="Enable Online Web RAG across all setups (off by default)")
    parser.add_argument("--pace", type=float, default=0.0, help="Seconds to pause between calls to avoid 429s")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint JSON file for atomic resume")
    parser.add_argument("--export-spotcheck", type=Path, default=None, help="Export sample for human vs judge check")
    parser.add_argument("--spotcheck-count", type=int, default=20, help="Number of items to sample for spot-check")
    parser.add_argument("--calibrate", action="store_true", help="Save measured always_large baseline (dev split only)")
    args = parser.parse_args()
    selected = [s.strip() for s in args.setups.split(",") if s.strip()] if args.setups else None

    try:
        asyncio.run(
            run_evaluation(
                dataset_path=args.dataset,
                docs_dir=args.docs_dir,
                clear_sample_docs=args.clear_sample_docs,
                repeats=args.repeats,
                enable_web=args.web,
                pace_seconds=args.pace,
                checkpoint_path=args.checkpoint,
                export_spotcheck=args.export_spotcheck,
                spotcheck_count=args.spotcheck_count,
                calibrate_baseline=args.calibrate,
                selected_setups=selected,
            )
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
