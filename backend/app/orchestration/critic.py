"""Stage 2 Orchestration Critic: conditional review, disagreement detection, and max-1 subtask retry."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from ..config import settings
from ..groq_client import GroqAPIError, groq_client
from ..schemas import ComplexityProfile
from .schemas import CriticOutcome, ExecutionPlan, WorkerExecutionResult, WorkerSpec
from .security import UNTRUSTED_WORKER_SYSTEM_DIRECTIVE, wrap_untrusted_worker_output

_PCT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
_DOLLAR_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
_CONFLICT_PAIRS = (
    (r"\bsafe\b", r"\b(?:contraindicated|unsafe|avoid)\b"),
    (r"\bnot found\b", r"\bconfirmed\b"),
    (r"\bno matching\b", r"\baccording to\b"),
)


def detect_worker_disagreement(results: List[WorkerExecutionResult]) -> Tuple[bool, Optional[str]]:
    """Detect concrete contradictions across 2+ completed worker outputs."""
    completed = [r for r in results if r.success and r.output.strip()]
    if len(completed) < 2:
        return False, None

    # 1. Explicit polarity contradictions between distinct workers (exclusive polarity only)
    lowered = [(r.subtask_id, r.worker_name, r.output.lower()) for r in completed]
    for i in range(len(lowered)):
        for j in range(i + 1, len(lowered)):
            id_a, name_a, txt_a = lowered[i]
            id_b, name_b, txt_b = lowered[j]
            for pos_pat, neg_pat in _CONFLICT_PAIRS:
                a_pos = bool(re.search(pos_pat, txt_a))
                a_neg = bool(re.search(neg_pat, txt_a))
                b_pos = bool(re.search(pos_pat, txt_b))
                b_neg = bool(re.search(neg_pat, txt_b))
                if (a_pos and not a_neg and b_neg and not b_pos) or (
                    a_neg and not a_pos and b_pos and not b_neg
                ):
                    return (
                        True,
                        f"Workers '{name_a}' ({id_a}) and '{name_b}' ({id_b}) contain conflicting signals.",
                    )

    # 2. Disagreement between calculator exact dollar/percentage figure and downstream writer/specialist
    calc_outputs = [r for r in completed if r.worker_name == "calculator"]
    llm_outputs = [r for r in completed if r.worker_name in ("writer_reasoner", "specialist")]
    if calc_outputs and llm_outputs:
        calc_nums = set(_PCT_RE.findall(" ".join(c.output for c in calc_outputs)))
        calc_dollars = {
            m.replace(",", "") for m in _DOLLAR_RE.findall(" ".join(c.output for c in calc_outputs))
        }
        for llm_r in llm_outputs:
            llm_pcts = set(_PCT_RE.findall(llm_r.output))
            llm_dollars = {m.replace(",", "") for m in _DOLLAR_RE.findall(llm_r.output)}
            if calc_nums and llm_pcts and llm_pcts.isdisjoint(calc_nums):
                return (
                    True,
                    f"Calculator percentages {sorted(calc_nums)} disagree with {llm_r.worker_name} ({llm_r.subtask_id}) percentages {sorted(llm_pcts)}.",
                )
            if calc_dollars and llm_dollars and llm_dollars.isdisjoint(calc_dollars):
                return (
                    True,
                    f"Calculator dollar figures {sorted(calc_dollars)} disagree with {llm_r.worker_name} ({llm_r.subtask_id}) figures {sorted(llm_dollars)}.",
                )

    return False, None


def evaluate_critic_triggers(
    profile: ComplexityProfile,
    worker_results: List[WorkerExecutionResult],
    worker_specs: Dict[str, WorkerSpec],
) -> List[str]:
    """Return trigger reasons. Critic runs ONLY if this list is non-empty."""
    reasons: List[str] = []

    # 1. Risk flag set
    high_risk_worker = any(
        (worker_specs.get(r.worker_name) is not None and worker_specs[r.worker_name].risk_level == "high")
        for r in worker_results
    )
    if profile.risk_level == "high" or profile.needs_verification or high_risk_worker:
        reasons.append("risk_flag")

    # 2. Any worker failed / rejected / disabled / skipped
    if any(not r.success for r in worker_results):
        reasons.append("worker_failure")

    # 3. Worker outputs disagree
    disagreed, _ = detect_worker_disagreement(worker_results)
    if disagreed:
        reasons.append("output_disagreement")

    return reasons


class OrchestrationCritic:
    """Conditional critic that audits risky, failed, or conflicting orchestration runs (max 1 retry)."""

    def __init__(self, critic_tier: str = "medium") -> None:
        self.critic_tier = critic_tier

    async def review(
        self,
        query: str,
        plan: ExecutionPlan,
        worker_results: List[WorkerExecutionResult],
        draft_answer: str,
        trigger_reasons: List[str],
    ) -> CriticOutcome:
        model_spec = settings.models[self.critic_tier]
        if not trigger_reasons:
            return CriticOutcome(
                triggered=False,
                trigger_reasons=[],
                verdict="pass",
                critique="Critic skipped: no risk flag, worker failure, or output disagreement.",
                critic_model=model_spec.model_id,
                critic_tier=self.critic_tier,
            )

        blocks = "\n\n".join(
            wrap_untrusted_worker_output(
                subtask_id=r.subtask_id,
                worker_name=r.worker_name,
                status=r.status,
                text=r.output,
                error=r.error,
            )
            for r in worker_results
        )
        draft_block = wrap_untrusted_worker_output(
            subtask_id="draft_final",
            worker_name="synthesizer",
            status="completed",
            text=draft_answer,
        )

        # Pick a sensible deterministic demo verdict based on real triggers
        failed_llm_ids = [
            r.subtask_id
            for r in worker_results
            if not r.success and r.worker_name in ("writer_reasoner", "specialist")
        ]
        if "output_disagreement" in trigger_reasons:
            llm_targets = [
                r.subtask_id
                for r in worker_results
                if r.worker_name in ("writer_reasoner", "specialist")
            ]
            demo_verdict = {
                "verdict": "revise_subtask" if llm_targets else "flag_unresolvable",
                "target_subtask_id": llm_targets[-1] if llm_targets else None,
                "critique": "Detected conflicting numbers or claims between upstream tool output and synthesis; retrying synthesis on a stronger tier.",
            }
        elif failed_llm_ids:
            demo_verdict = {
                "verdict": "revise_subtask",
                "target_subtask_id": failed_llm_ids[0],
                "critique": f"Subtask '{failed_llm_ids[0]}' failed; retrying once on a higher tier.",
            }
        elif "worker_failure" in trigger_reasons:
            demo_verdict = {
                "verdict": "flag_unresolvable",
                "target_subtask_id": None,
                "critique": "A deterministic worker or tool step failed; flagged transparently rather than fabricating missing results.",
            }
        else:
            demo_verdict = {
                "verdict": "pass",
                "target_subtask_id": None,
                "critique": "High-risk review passed: safeguards, grounding, and consistency verified.",
            }

        messages = [
            {
                "role": "system",
                "content": (
                    "You are NeuroRoute's Orchestration Critic. Audit the worker outputs and draft "
                    "final answer strictly for factual accuracy, consistency, safety, and honest "
                    "reporting of failures. Return ONLY valid JSON:\n"
                    "{\n"
                    '  "verdict": "pass" | "revise_subtask" | "flag_unresolvable",\n'
                    '  "target_subtask_id": "<existing subtask id or null>",\n'
                    '  "critique": "<1-2 concise sentences>"\n'
                    "}\n"
                    "Use 'revise_subtask' ONLY if retrying one specific LLM subtask on a stronger "
                    "tier can fix a real flaw or contradiction. Never invent missing tool data. "
                    + UNTRUSTED_WORKER_SYSTEM_DIRECTIVE
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User Question:\n{query}\n\n"
                    f"Critic Triggers: {', '.join(trigger_reasons)}\n"
                    f"Subtask IDs: {[st.id for st in plan.subtasks]}\n\n"
                    f"Worker Outputs:\n{blocks}\n\n"
                    f"Draft Final Answer:\n{draft_block}"
                ),
            },
        ]

        response_fmt = {"type": "json_object"} if model_spec.supports_json_mode else None
        try:
            res = await groq_client.chat_completion(
                tier=self.critic_tier,
                messages=messages,
                max_tokens=320,
                temperature=0.0,
                context_hints={
                    "role": "planner",
                    "user_query": query,
                    "planner_demo_json": json.dumps(demo_verdict),
                },
                response_format=response_fmt,
            )
        except GroqAPIError as exc:
            return CriticOutcome(
                triggered=True,
                trigger_reasons=trigger_reasons,
                verdict="flag_unresolvable",
                critique=f"Critic check could not complete: {exc.message}",
                critic_model=model_spec.model_id,
                critic_tier=self.critic_tier,
            )

        verdict = "pass"
        target_id: Optional[str] = None
        critique = "Critic review completed."
        raw = res.content.strip()
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            raw = fence.group(1).strip()
        try:
            parsed = json.loads(raw)
            v = str(parsed.get("verdict", "pass")).strip().lower()
            if v in ("pass", "revise_subtask", "flag_unresolvable"):
                verdict = v
            tid = parsed.get("target_subtask_id")
            if isinstance(tid, str) and tid in {st.id for st in plan.subtasks}:
                target_id = tid
            if isinstance(parsed.get("critique"), str) and parsed["critique"].strip():
                critique = parsed["critique"].strip()[:400]
        except Exception:
            verdict = "flag_unresolvable"
            critique = "Critic returned unparseable verdict; flagging answer for transparency."

        if verdict == "revise_subtask" and not target_id:
            verdict = "flag_unresolvable"

        return CriticOutcome(
            triggered=True,
            trigger_reasons=trigger_reasons,
            verdict=verdict,  # type: ignore[arg-type]
            target_subtask_id=target_id,
            critique=critique,
            critic_model=res.model_id,
            critic_tier=self.critic_tier,
            cost_usd=res.cost_usd,
            latency_ms=res.latency_ms,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            simulated=res.simulated,
        )
