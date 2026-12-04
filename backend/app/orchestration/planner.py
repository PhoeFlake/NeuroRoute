"""Cheap-model JSON planner with DAG validation, repair retry, and fallback telemetry."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from ..config import settings
from ..groq_client import GroqAPIError, groq_client
from ..schemas import BudgetConfig, ComplexityProfile
from .registry import WorkerRegistry
from .schemas import ExecutionPlan, PlannerOutcome, SubtaskSpec, TierName, WorkerSpec

MAX_PLANNER_SUBTASKS = 5
MIN_PLANNER_SUBTASKS = 2
MAX_PLANNER_DEPTH = 3


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


def validate_plan_dag(
    plan: ExecutionPlan,
    registry: WorkerRegistry,
    max_depth: int = MAX_PLANNER_DEPTH,
) -> List[List[SubtaskSpec]]:
    """Validate plan semantics, tool permissions, acyclicity, and max depth; return topological waves."""
    if not (MIN_PLANNER_SUBTASKS <= len(plan.subtasks) <= MAX_PLANNER_SUBTASKS):
        raise ValueError(
            f"Plan must contain between {MIN_PLANNER_SUBTASKS} and {MAX_PLANNER_SUBTASKS} subtasks "
            f"(got {len(plan.subtasks)})."
        )

    by_id: Dict[str, SubtaskSpec] = {}
    for st in plan.subtasks:
        if st.id in by_id:
            raise ValueError(f"Duplicate subtask id '{st.id}'.")
        worker = registry.get(st.worker)
        if worker is None:
            raise ValueError(f"Unknown worker '{st.worker}' in subtask '{st.id}'.")
        if not worker.spec.enabled:
            raise ValueError(f"Worker '{st.worker}' in subtask '{st.id}' is disabled.")

        # Validate any requested_tools upfront against the worker's allowed_tools
        req_tools = st.inputs.get("requested_tools") or []
        if isinstance(req_tools, str):
            req_tools = [req_tools]
        if isinstance(req_tools, list) and req_tools:
            err = worker.validate_tool_request([str(t).strip() for t in req_tools])
            if err:
                raise ValueError(f"Subtask '{st.id}' invalid tool request: {err}")

        by_id[st.id] = st

    # Build dependency graph & check references
    in_degree: Dict[str, int] = {sid: 0 for sid in by_id}
    children: Dict[str, List[str]] = defaultdict(list)
    for st in plan.subtasks:
        for dep in st.depends_on:
            if dep == st.id:
                raise ValueError(f"Subtask '{st.id}' cannot depend on itself.")
            if dep not in by_id:
                raise ValueError(f"Subtask '{st.id}' depends on unknown subtask '{dep}'.")
            children[dep].append(st.id)
            in_degree[st.id] += 1

    # Kahn's algorithm grouped by topological wave (wave index + 1 == longest-path depth)
    queue = deque(sorted(sid for sid, deg in in_degree.items() if deg == 0))
    waves: List[List[SubtaskSpec]] = []
    visited = 0

    while queue:
        wave_ids = list(queue)
        queue.clear()
        waves.append([by_id[sid] for sid in wave_ids])
        visited += len(wave_ids)
        next_ready: List[str] = []
        for sid in wave_ids:
            for ch in children[sid]:
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    next_ready.append(ch)
        for nxt in sorted(next_ready):
            queue.append(nxt)

    if visited != len(by_id):
        raise ValueError("Plan dependency graph contains a cycle.")

    if len(waves) > max_depth:
        raise ValueError(
            f"Plan DAG depth {len(waves)} exceeds maximum allowed depth {max_depth}."
        )

    return waves


def _build_demo_plan_json(
    query: str,
    profile: ComplexityProfile,
    budget: BudgetConfig,
    offered: List[WorkerSpec],
) -> str:
    """Deterministic valid JSON plan for Demo mode (exercises real parser, validator, and executor)."""
    names = {w.name for w in offered}
    subtasks: List[Dict[str, Any]] = []
    step_num = 1
    evidence_ids: List[str] = []

    if profile.needs_rag and budget.allow_rag and "document_retriever" in names:
        sid = f"s{step_num}"
        subtasks.append(
            {
                "id": sid,
                "worker": "document_retriever",
                "instruction": f"Retrieve internal document passages relevant to: {query[:180]}",
                "inputs": {"search_query": query[:240], "top_k": 3},
                "depends_on": [],
            }
        )
        evidence_ids.append(sid)
        step_num += 1

    if profile.needs_tool and budget.allow_tools and "calculator" in names:
        sid = f"s{step_num}"
        subtasks.append(
            {
                "id": sid,
                "worker": "calculator",
                "instruction": f"Compute exact numeric figures for: {query[:180]}",
                "inputs": {
                    "expression_text": query[:280],
                    "tool_hint": profile.detected_tool or "calculator",
                },
                "depends_on": [],
            }
        )
        evidence_ids.append(sid)
        step_num += 1

    if profile.needs_web_search and budget.allow_web_search and "web_researcher" in names:
        sid = f"s{step_num}"
        subtasks.append(
            {
                "id": sid,
                "worker": "web_researcher",
                "instruction": f"Search public web references for: {query[:180]}",
                "inputs": {"search_query": query[:200], "max_results": 3},
                "depends_on": [],
            }
        )
        evidence_ids.append(sid)
        step_num += 1

    if profile.risk_level == "high" and "specialist" in names:
        sid = f"s{step_num}"
        subtasks.append(
            {
                "id": sid,
                "worker": "specialist",
                "instruction": f"Review {profile.domain} risks and required safeguards.",
                "inputs": {
                    "role_prompt": f"{profile.domain} risk and safety specialist",
                    "requested_tools": [],
                },
                "depends_on": list(evidence_ids),
            }
        )
        evidence_ids = [sid]
        step_num += 1

    # Ensure at least 2 subtasks (minimum required by planner contract)
    if not evidence_ids and "specialist" in names:
        sid = f"s{step_num}"
        subtasks.append(
            {
                "id": sid,
                "worker": "specialist",
                "instruction": f"Analyze core technical or domain constraints for: {query[:180]}",
                "inputs": {
                    "role_prompt": f"{profile.domain} analyst",
                    "requested_tools": [],
                },
                "depends_on": [],
            }
        )
        evidence_ids.append(sid)
        step_num += 1

    final_worker = "writer_reasoner" if "writer_reasoner" in names else next(iter(names))
    subtasks.append(
        {
            "id": f"s{step_num}",
            "worker": final_worker,
            "instruction": "Synthesize all verified worker findings into a clear, direct final answer.",
            "inputs": {"focus": query[:220]},
            "depends_on": list(evidence_ids),
        }
    )

    plan_obj = {
        "goal": f"Answer user request via structured delegation: {query[:160]}",
        "subtasks": subtasks[:MAX_PLANNER_SUBTASKS],
        "synthesis_instruction": "Combine upstream worker findings clearly and cite any sources used.",
    }
    return json.dumps(plan_obj)


class OrchestrationPlanner:
    """Single cheap-model call that emits a validated 2-5 subtask DAG JSON plan (max 1 repair retry)."""

    def __init__(
        self,
        registry: WorkerRegistry,
        planner_tier: Optional[TierName] = None,
        max_workers_in_prompt: int = 5,
    ) -> None:
        self.registry = registry
        self.planner_tier: TierName = planner_tier or settings.planner_tier  # type: ignore[assignment]
        self.max_workers_in_prompt = max_workers_in_prompt

    def _build_messages(
        self,
        query: str,
        offered_specs: List[WorkerSpec],
        budget: BudgetConfig,
        repair_error: Optional[str] = None,
        prior_bad_output: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        workers_json = json.dumps([w.planner_summary() for w in offered_specs], indent=2)
        constraints = [
            f"- allow_rag={budget.allow_rag}",
            f"- allow_tools={budget.allow_tools}",
            f"- allow_web_search={budget.allow_web_search}",
        ]
        sys_prompt = (
            "You are NeuroRoute's Task Planner. Decompose the user's request into a DAG of 2 to 5 "
            "subtasks using ONLY the registered workers listed below. Respond ONLY with a valid JSON "
            "object matching this exact schema:\n"
            "{\n"
            '  "goal": "<short goal>",\n'
            '  "subtasks": [\n'
            "    {\n"
            '      "id": "s1",\n'
            '      "worker": "<worker name from catalog>",\n'
            '      "instruction": "<concise subtask instruction>",\n'
            '      "inputs": {},\n'
            '      "depends_on": []\n'
            "    }\n"
            "  ],\n"
            '  "synthesis_instruction": "<how to combine worker outputs>"\n'
            "}\n"
            "STRICT RULES:\n"
            "1. Emit between 2 and 5 subtasks. Maximum DAG depth is 3 waves.\n"
            "2. Use ONLY worker names from the catalog. Never invent tools or workers.\n"
            "3. dependencies must be acyclic and reference earlier subtask ids.\n"
            "4. specialist uses NO tools by default and may only request rag_search or calculator.\n"
            "5. End with a writer_reasoner (or specialist) subtask that depends on earlier evidence subtasks.\n"
            "6. Respect request flags:\n" + "\n".join(constraints)
        )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"Available Workers (top {len(offered_specs)}):\n{workers_json}\n\n"
                    f"User Request:\n{query}"
                ),
            },
        ]
        if repair_error and prior_bad_output is not None:
            messages.append({"role": "assistant", "content": prior_bad_output[:800]})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON plan failed validation with error: {repair_error}\n"
                        "Return a corrected valid JSON object only."
                    ),
                }
            )
        return messages

    async def plan(
        self,
        query: str,
        profile: ComplexityProfile,
        budget: BudgetConfig,
    ) -> Tuple[PlannerOutcome, List[List[SubtaskSpec]]]:
        offered = self.registry.select_top_k(
            query, k=self.max_workers_in_prompt, include_disabled=False
        )
        offered_names = [w.name for w in offered]
        model_spec = settings.models[self.planner_tier]
        use_json_mode = bool(model_spec.supports_json_mode)
        response_fmt = {"type": "json_object"} if use_json_mode else None

        total_cost = 0.0
        total_latency = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        any_simulated = False
        used_model_id = model_spec.model_id

        if len(offered) == 0:
            return (
                PlannerOutcome(
                    plan=None,
                    planner_model=used_model_id,
                    planner_tier=self.planner_tier,
                    json_mode_used=use_json_mode,
                    attempts=0,
                    fell_back=True,
                    error_reason="No enabled workers available in registry.",
                    workers_offered=[],
                ),
                [],
            )

        demo_json = _build_demo_plan_json(query, profile, budget, offered)
        repair_error: Optional[str] = None
        prior_raw: Optional[str] = None

        for attempt in (1, 2):
            messages = self._build_messages(
                query=query,
                offered_specs=offered,
                budget=budget,
                repair_error=repair_error,
                prior_bad_output=prior_raw,
            )
            try:
                res = await groq_client.chat_completion(
                    tier=self.planner_tier,
                    messages=messages,
                    max_tokens=650,
                    temperature=0.0,
                    context_hints={
                        "role": "planner",
                        "user_query": query,
                        "planner_demo_json": demo_json,
                    },
                    response_format=response_fmt,
                )
            except GroqAPIError as exc:
                return (
                    PlannerOutcome(
                        plan=None,
                        planner_model=used_model_id,
                        planner_tier=self.planner_tier,
                        json_mode_used=use_json_mode,
                        attempts=attempt,
                        first_try_valid=False,
                        repaired=(attempt == 2),
                        fell_back=True,
                        cost_usd=round(total_cost, 6),
                        latency_ms=round(total_latency, 2),
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        simulated=any_simulated,
                        error_reason=f"Planner API error: {exc.message}",
                        workers_offered=offered_names,
                    ),
                    [],
                )

            used_model_id = res.model_id
            total_cost = round(total_cost + res.cost_usd, 6)
            total_latency = round(total_latency + res.latency_ms, 2)
            total_prompt_tokens += res.prompt_tokens
            total_completion_tokens += res.completion_tokens
            any_simulated = any_simulated or res.simulated

            raw = _strip_json_fences(res.content)
            try:
                parsed = json.loads(raw)
                plan_obj = ExecutionPlan.model_validate(parsed)
                waves = validate_plan_dag(plan_obj, self.registry, max_depth=MAX_PLANNER_DEPTH)
                return (
                    PlannerOutcome(
                        plan=plan_obj,
                        planner_model=used_model_id,
                        planner_tier=self.planner_tier,
                        json_mode_used=use_json_mode,
                        attempts=attempt,
                        first_try_valid=(attempt == 1),
                        repaired=(attempt == 2),
                        fell_back=False,
                        cost_usd=total_cost,
                        latency_ms=total_latency,
                        prompt_tokens=total_prompt_tokens,
                        completion_tokens=total_completion_tokens,
                        simulated=any_simulated,
                        workers_offered=offered_names,
                    ),
                    waves,
                )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                repair_error = str(exc)[:300]
                prior_raw = res.content

        # Both attempt 1 and repair attempt 2 failed -> fall back cleanly with all cost counted
        return (
            PlannerOutcome(
                plan=None,
                planner_model=used_model_id,
                planner_tier=self.planner_tier,
                json_mode_used=use_json_mode,
                attempts=2,
                first_try_valid=False,
                repaired=False,
                fell_back=True,
                cost_usd=total_cost,
                latency_ms=total_latency,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                simulated=any_simulated,
                error_reason=f"Planner validation failed after repair retry: {repair_error}",
                workers_offered=offered_names,
            ),
            [],
        )
