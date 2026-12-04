"""Topological DAG orchestration runner with gate bypass, budget/loop guards, and honest fallback."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..config import settings
from ..estimator import complexity_estimator
from ..groq_client import GroqAPIError, groq_client
from ..optimizer import self_optimizer
from ..schemas import (
    ComplexityProfile,
    ConfidenceAssessment,
    DAGEdge,
    DAGNode,
    ExecutionMetrics,
    InferenceRequest,
    InferenceResponse,
    RetrievedChunk,
    ToolExecutionResult,
    WebSource,
)
from .controls import BudgetController, LoopGuard
from .critic import OrchestrationCritic, evaluate_critic_triggers
from .gate import should_orchestrate
from .planner import MAX_PLANNER_DEPTH, MAX_PLANNER_SUBTASKS, OrchestrationPlanner
from .registry import WorkerContext, WorkerRegistry
from .schemas import (
    CriticOutcome,
    OrchestrationTrace,
    PlannerOutcome,
    SubtaskSpec,
    TierName,
    WorkerExecutionResult,
)
from .security import UNTRUSTED_WORKER_SYSTEM_DIRECTIVE, wrap_untrusted_worker_output
from .workers import build_default_registry

EventCallback = Callable[[Dict[str, Any]], Awaitable[None]]

_TIER_ORDER: Dict[str, int] = {"small": 0, "medium": 1, "large": 2}
_TIER_BY_RANK: Dict[int, TierName] = {0: "small", 1: "medium", 2: "large"}


def _resolve_worker_tier(min_tier: TierName, suggested_tier: str, risk_level: str) -> TierName:
    rank = max(
        _TIER_ORDER.get(min_tier, 0),
        _TIER_ORDER.get(suggested_tier, 0),
    )
    if risk_level == "high":
        rank = max(rank, _TIER_ORDER["large"])
    return _TIER_BY_RANK[min(2, rank)]


class OrchestrationRunner:
    """Executes Stage 1 orchestrated pipelines while keeping the existing adaptive path intact."""

    def __init__(
        self,
        registry: Optional[WorkerRegistry] = None,
        planner: Optional[OrchestrationPlanner] = None,
        critic: Optional[OrchestrationCritic] = None,
    ) -> None:
        self.registry = registry or build_default_registry()
        self.planner = planner or OrchestrationPlanner(self.registry)
        self.critic = critic or OrchestrationCritic()

    async def execute(
        self,
        request: InferenceRequest,
        fallback_executor: Any,
        on_event: Optional[EventCallback] = None,
        persist: bool = True,
    ) -> InferenceResponse:
        from ..executor import evaluate_confidence, summarize_execution_mode

        run_id = f"nr-{uuid.uuid4().hex[:10]}"
        timestamp = datetime.now(timezone.utc).isoformat()
        effective_query = request.query.strip()

        async def emit(event_type: str, payload: Dict[str, Any]) -> None:
            if on_event:
                await on_event({"type": event_type, "run_id": run_id, **payload})

        # Step 1: Complexity estimate (same estimator, zero extra model calls)
        profile = complexity_estimator.estimate(
            query=effective_query,
            budget=request.budget,
            has_image=bool(request.image_base64),
            has_audio=bool(request.audio_base64),
            small_to_medium_threshold=self_optimizer.small_to_medium,
            medium_to_large_threshold=self_optimizer.medium_to_large,
            rag_similarity_threshold=self_optimizer.rag_similarity,
            force_escalation_demo=request.force_escalation_demo,
        )

        # Step 2: Router-bypass gate (simple queries bypass orchestration with 0 extra calls)
        trigger, gate_reason = should_orchestrate(
            query=effective_query,
            profile=profile,
            mode=request.mode,
            small_to_medium_threshold=self_optimizer.small_to_medium,
        )
        if not trigger:
            adaptive_req = request.model_copy(update={"mode": "adaptive"})
            resp = await fallback_executor.execute(
                adaptive_req,
                on_event=on_event,
                persist=persist,
            )
            trace = OrchestrationTrace(
                triggered=False,
                mode=request.mode,
                bypass_reason=gate_reason,
                fell_back_to_adaptive=False,
            )
            return resp.model_copy(
                update={
                    "mode": request.mode,
                    "orchestration": trace.model_dump(),
                }
            )

        # Step 3: Planner call (1 cheap-model call, max 1 repair retry)
        await emit("status", {"message": "Planning subtasks with registered workers..."})
        planner_outcome, waves = await self.planner.plan(
            query=effective_query,
            profile=profile,
            budget=request.budget,
        )
        if persist:
            self_optimizer.record_planner_run(run_id, planner_outcome)

        # Step 4: Fallback to existing adaptive pipeline if planner failed (counting planner cost/latency!)
        if planner_outcome.fell_back or planner_outcome.plan is None:
            return await self._fallback_with_planner_accounting(
                request=request,
                fallback_executor=fallback_executor,
                planner_outcome=planner_outcome,
                on_event=on_event,
                persist=persist,
            )

        plan = planner_outcome.plan
        budget_ctrl = BudgetController(
            max_cost_usd=request.budget.max_cost_usd,
            max_latency_ms=float(request.budget.max_latency_ms),
            max_subtasks=MAX_PLANNER_SUBTASKS,
            max_depth=MAX_PLANNER_DEPTH,
        )
        budget_ctrl.record_overhead(planner_outcome.cost_usd, planner_outcome.latency_ms)
        loop_guard = LoopGuard()

        call_simulated_flags: List[bool] = [planner_outcome.simulated]
        collected_rag_chunks: List[RetrievedChunk] = []
        collected_web_sources: List[WebSource] = []
        collected_tool_results: List[ToolExecutionResult] = []
        results_by_id: Dict[str, WorkerExecutionResult] = {}
        ordered_results: List[WorkerExecutionResult] = []

        # Build initial DAG nodes/edges for estimator + planner
        nodes: List[DAGNode] = [
            DAGNode(
                id="input_estimator",
                label="Complexity & Gate",
                node_type="estimator",
                stage=0,
                lane=0,
                status="completed",
                latency_ms=profile.estimator_latency_ms,
                output_preview=(
                    f"Complexity {profile.complexity_score:.2f} | Risk: {profile.risk_level} | "
                    "Orchestrated"
                ),
                metadata={
                    "complexity_score": profile.complexity_score,
                    "risk_level": profile.risk_level,
                    "domain": profile.domain,
                    "gate_reason": gate_reason,
                },
            ),
            DAGNode(
                id="orchestration_planner",
                label="Task Planner",
                node_type="planner",
                model_id=planner_outcome.planner_model,
                tier=planner_outcome.planner_tier,
                stage=1,
                lane=0,
                status="completed",
                latency_ms=planner_outcome.latency_ms,
                prompt_tokens=planner_outcome.prompt_tokens,
                completion_tokens=planner_outcome.completion_tokens,
                cost_usd=planner_outcome.cost_usd,
                output_preview=(
                    f"Planned {len(plan.subtasks)} subtasks in {len(waves)} waves "
                    f"(attempts={planner_outcome.attempts})"
                ),
                metadata={
                    "attempts": planner_outcome.attempts,
                    "first_try_valid": planner_outcome.first_try_valid,
                    "repaired": planner_outcome.repaired,
                    "json_mode_used": planner_outcome.json_mode_used,
                    "simulated": planner_outcome.simulated,
                },
            ),
        ]
        edges: List[DAGEdge] = [
            DAGEdge(
                id="e-est-planner",
                source="input_estimator",
                target="orchestration_planner",
                label="delegate",
            )
        ]

        # Step 5: Execute DAG wave-by-wave (topological order)
        for wave_idx, wave in enumerate(waves):
            stage_num = 2 + wave_idx
            runnable: List[tuple[SubtaskSpec, Any, WorkerContext]] = []
            wave_results: List[WorkerExecutionResult] = []

            for lane_idx, subtask in enumerate(wave):
                worker = self.registry.get(subtask.worker)
                if worker is None:
                    res = WorkerExecutionResult(
                        subtask_id=subtask.id,
                        worker_name=subtask.worker,
                        tier="unknown",
                        status="failed",
                        success=False,
                        output="",
                        error=f"Worker '{subtask.worker}' not found in registry.",
                        wave=wave_idx,
                    )
                    wave_results.append(res)
                    continue

                # Loop guard check
                ok_loop, loop_err = loop_guard.check_and_register(
                    subtask.id, subtask.worker, subtask.instruction, subtask.inputs
                )
                if not ok_loop:
                    res = WorkerExecutionResult(
                        subtask_id=subtask.id,
                        worker_name=subtask.worker,
                        tier=worker.spec.min_tier,
                        status="skipped_loop",
                        success=False,
                        output="",
                        error=loop_err,
                        wave=wave_idx,
                    )
                    wave_results.append(res)
                    continue

                # Disabled stub check (e.g. code_runner)
                if not worker.spec.enabled:
                    stub_ctx = WorkerContext(
                        run_id=run_id,
                        query=effective_query,
                        subtask=subtask,
                        profile=profile,
                        budget=request.budget,
                        tier="disabled",
                        upstream_results=dict(results_by_id),
                        wave=wave_idx,
                    )
                    res = await worker.execute(stub_ctx)
                    wave_results.append(res)
                    continue

                # Budget controller check
                ok_budget, budget_err = budget_ctrl.can_execute(subtask.id, worker.spec)
                if not ok_budget:
                    res = WorkerExecutionResult(
                        subtask_id=subtask.id,
                        worker_name=subtask.worker,
                        tier=worker.spec.min_tier,
                        status="skipped_budget",
                        success=False,
                        output="",
                        error=budget_err,
                        wave=wave_idx,
                    )
                    wave_results.append(res)
                    continue

                tier = _resolve_worker_tier(
                    min_tier=worker.spec.min_tier,
                    suggested_tier=subtask.tier_override or profile.estimated_tier,
                    risk_level=profile.risk_level,
                )
                ctx = WorkerContext(
                    run_id=run_id,
                    query=effective_query,
                    subtask=subtask,
                    profile=profile,
                    budget=request.budget,
                    tier=tier,
                    upstream_results=dict(results_by_id),
                    collected_rag_chunks=collected_rag_chunks,
                    collected_web_sources=collected_web_sources,
                    collected_tool_results=collected_tool_results,
                    wave=wave_idx,
                )
                runnable.append((subtask, worker, ctx))

            async def _run_with_timeout(
                subtask: SubtaskSpec, worker: Any, ctx: WorkerContext
            ) -> WorkerExecutionResult:
                t0 = time.perf_counter()
                try:
                    return await asyncio.wait_for(
                        worker.execute(ctx), timeout=worker.spec.timeout_s
                    )
                except asyncio.TimeoutError:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    return WorkerExecutionResult(
                        subtask_id=subtask.id,
                        worker_name=worker.spec.name,
                        tier=ctx.tier,
                        status="failed",
                        success=False,
                        output="",
                        latency_ms=elapsed,
                        error=f"Worker '{worker.spec.name}' timed out after {worker.spec.timeout_s}s.",
                        wave=ctx.wave,
                    )
                except Exception as exc:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                    return WorkerExecutionResult(
                        subtask_id=subtask.id,
                        worker_name=worker.spec.name,
                        tier=ctx.tier,
                        status="failed",
                        success=False,
                        output="",
                        latency_ms=elapsed,
                        error=f"Worker '{worker.spec.name}' crashed: {str(exc)[:180]}",
                        wave=ctx.wave,
                    )

            if runnable:
                executed = await asyncio.gather(
                    *(_run_with_timeout(st, w, c) for st, w, c in runnable)
                )
                wave_results.extend(executed)

            # Preserve wave order matching subtask list
            res_map_wave = {r.subtask_id: r for r in wave_results}
            wave_costs: List[float] = []
            wave_lats: List[float] = []
            ran_count = 0

            for lane_idx, subtask in enumerate(wave):
                w_res = res_map_wave[subtask.id]
                results_by_id[subtask.id] = w_res
                ordered_results.append(w_res)

                if w_res.model_id:
                    call_simulated_flags.append(w_res.simulated)
                if w_res.status not in ("skipped_budget", "skipped_loop"):
                    ran_count += 1
                    wave_costs.append(w_res.cost_usd)
                    wave_lats.append(w_res.latency_ms)

                if persist:
                    self_optimizer.record_worker_run(run_id, w_res)

                node_status = (
                    "completed"
                    if w_res.status == "completed"
                    else ("skipped" if w_res.status.startswith("skipped") else "failed")
                )
                node_id = f"worker_{subtask.id}"
                nodes.append(
                    DAGNode(
                        id=node_id,
                        label=f"{subtask.worker} ({subtask.id})",
                        node_type="worker",
                        model_id=w_res.model_id,
                        tier=w_res.tier,
                        stage=stage_num,
                        lane=lane_idx,
                        status=node_status,
                        latency_ms=w_res.latency_ms,
                        prompt_tokens=w_res.prompt_tokens,
                        completion_tokens=w_res.completion_tokens,
                        cost_usd=w_res.cost_usd,
                        output_preview=(w_res.output or w_res.error or "")[:160],
                        metadata={
                            "worker_name": w_res.worker_name,
                            "subtask_id": w_res.subtask_id,
                            "worker_status": w_res.status,
                            "error": w_res.error,
                            "tools_used": w_res.tools_used,
                            "simulated": w_res.simulated,
                        },
                    )
                )
                if subtask.depends_on:
                    for dep_id in subtask.depends_on:
                        edges.append(
                            DAGEdge(
                                id=f"e-{dep_id}-{subtask.id}",
                                source=f"worker_{dep_id}",
                                target=node_id,
                            )
                        )
                else:
                    edges.append(
                        DAGEdge(
                            id=f"e-plan-{subtask.id}",
                            source="orchestration_planner",
                            target=node_id,
                        )
                    )

            budget_ctrl.record_wave(wave_costs, wave_lats, ran_count)

        # Step 6: Final answer selection / synthesis
        failed_results = [r for r in ordered_results if not r.success]
        final_wave_ids = {st.id for st in waves[-1]}
        final_llm_candidates = [
            results_by_id[sid]
            for sid in final_wave_ids
            if sid in results_by_id
            and results_by_id[sid].success
            and results_by_id[sid].worker_name in ("writer_reasoner", "specialist")
            and results_by_id[sid].output.strip()
        ]

        synth_model: Optional[str] = None
        synth_tier: Optional[str] = None
        synth_cost = 0.0
        synth_latency = 0.0
        final_stage = 2 + len(waves)

        if len(final_llm_candidates) == 1 and not failed_results:
            final_answer = final_llm_candidates[0].output.strip()
            answer_tier = final_llm_candidates[0].tier
        else:
            synth_tier = "large" if profile.risk_level == "high" else "medium"
            worker_blocks = "\n\n".join(
                wrap_untrusted_worker_output(
                    subtask_id=r.subtask_id,
                    worker_name=r.worker_name,
                    status=r.status,
                    text=r.output,
                    error=r.error,
                )
                for r in ordered_results
            )
            failure_note = (
                f"\nNote: {len(failed_results)} subtask(s) failed or were skipped; report any missing "
                "information honestly rather than fabricating it."
                if failed_results
                else ""
            )
            synth_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are NeuroRoute's Final Synthesizer. Combine the worker outputs below "
                        "into one clear, accurate final answer. Never fabricate facts, calculations, "
                        "or citations. " + UNTRUSTED_WORKER_SYSTEM_DIRECTIVE
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User Question:\n{effective_query}\n\n"
                        f"Synthesis Goal:\n{plan.synthesis_instruction}{failure_note}\n\n"
                        f"Worker Outputs:\n{worker_blocks}"
                    ),
                },
            ]
            synth_res = await groq_client.chat_completion(
                tier=synth_tier,
                messages=synth_messages,
                max_tokens=768,
                temperature=0.1,
                context_hints={
                    "user_query": effective_query,
                    "rag_chunks": [c.model_dump() for c in collected_rag_chunks],
                    "tool_results": [t.model_dump() for t in collected_tool_results],
                    "is_escalation_trap": False,
                },
            )
            call_simulated_flags.append(synth_res.simulated)
            final_answer = synth_res.content.strip()
            answer_tier = synth_tier
            synth_model = synth_res.model_id
            synth_cost = synth_res.cost_usd
            synth_latency = synth_res.latency_ms

            nodes.append(
                DAGNode(
                    id="orchestration_synthesizer",
                    label="Final Synthesizer",
                    node_type="synthesizer",
                    model_id=synth_res.model_id,
                    tier=synth_tier,
                    stage=final_stage,
                    lane=0,
                    status="completed",
                    latency_ms=synth_res.latency_ms,
                    prompt_tokens=synth_res.prompt_tokens,
                    completion_tokens=synth_res.completion_tokens,
                    cost_usd=synth_res.cost_usd,
                    output_preview=final_answer[:160],
                    metadata={"simulated": synth_res.simulated},
                )
            )
            for st in waves[-1]:
                edges.append(
                    DAGEdge(
                        id=f"e-{st.id}-synth",
                        source=f"worker_{st.id}",
                        target="orchestration_synthesizer",
                    )
                )
            final_stage += 1

        # Step 6b: Stage 2 Conditional Critic (runs ONLY on risk flag, worker failure, or disagreement)
        worker_specs_map = {s.name: s for s in self.registry.list_specs(include_disabled=True)}
        critic_triggers = evaluate_critic_triggers(profile, ordered_results, worker_specs_map)
        critic_outcome: Optional[CriticOutcome] = None
        if critic_triggers:
            critic_outcome = await self.critic.review(
                query=effective_query,
                plan=plan,
                worker_results=ordered_results,
                draft_answer=final_answer,
                trigger_reasons=critic_triggers,
            )
            if critic_outcome.cost_usd > 0 or critic_outcome.prompt_tokens > 0:
                call_simulated_flags.append(critic_outcome.simulated)
            budget_ctrl.record_overhead(critic_outcome.cost_usd, critic_outcome.latency_ms)

            critic_node_id = "orchestration_critic"
            nodes.append(
                DAGNode(
                    id=critic_node_id,
                    label="Critic Review",
                    node_type="critic",
                    model_id=critic_outcome.critic_model,
                    tier=critic_outcome.critic_tier,
                    stage=final_stage,
                    lane=0,
                    status="escalated" if critic_outcome.verdict == "revise_subtask" else "completed",
                    latency_ms=critic_outcome.latency_ms,
                    prompt_tokens=critic_outcome.prompt_tokens,
                    completion_tokens=critic_outcome.completion_tokens,
                    cost_usd=critic_outcome.cost_usd,
                    output_preview=f"{critic_outcome.verdict.upper()}: {critic_outcome.critique[:120]}",
                    metadata={
                        "triggers": critic_triggers,
                        "verdict": critic_outcome.verdict,
                        "target_subtask_id": critic_outcome.target_subtask_id,
                        "simulated": critic_outcome.simulated,
                    },
                )
            )
            prev_source = (
                "orchestration_synthesizer"
                if any(n.id == "orchestration_synthesizer" for n in nodes)
                else f"worker_{waves[-1][-1].id}"
            )
            edges.append(
                DAGEdge(
                    id="e-to-critic",
                    source=prev_source,
                    target=critic_node_id,
                    label="audit",
                )
            )
            final_stage += 1

            # Max 1 single-subtask retry total, stepped up 1 tier
            if (
                critic_outcome.verdict == "revise_subtask"
                and critic_outcome.target_subtask_id
            ):
                target_id = critic_outcome.target_subtask_id
                target_spec = next((st for st in plan.subtasks if st.id == target_id), None)
                target_worker = self.registry.get(target_spec.worker) if target_spec else None
                prior_res = results_by_id.get(target_id)

                if target_spec and target_worker and target_worker.spec.enabled:
                    ok_budget, _ = budget_ctrl.can_execute(f"{target_id}_retry", target_worker.spec)
                    if ok_budget:
                        prior_tier = (
                            prior_res.tier
                            if prior_res and prior_res.tier in _TIER_ORDER
                            else target_worker.spec.min_tier
                        )
                        stepped_tier = _TIER_BY_RANK[min(2, _TIER_ORDER.get(prior_tier, 0) + 1)]
                        revised_subtask = target_spec.model_copy(
                            update={
                                "instruction": (
                                    f"{target_spec.instruction}\n"
                                    f"[Critic revision guidance]: {critic_outcome.critique}"
                                )[:1200]
                            }
                        )
                        retry_ctx = WorkerContext(
                            run_id=run_id,
                            query=effective_query,
                            subtask=revised_subtask,
                            profile=profile,
                            budget=request.budget,
                            tier=stepped_tier,
                            upstream_results=dict(results_by_id),
                            collected_rag_chunks=collected_rag_chunks,
                            collected_web_sources=collected_web_sources,
                            collected_tool_results=collected_tool_results,
                            wave=len(waves),
                        )
                        try:
                            retry_res = await asyncio.wait_for(
                                target_worker.execute(retry_ctx),
                                timeout=target_worker.spec.timeout_s,
                            )
                        except asyncio.TimeoutError:
                            retry_res = WorkerExecutionResult(
                                subtask_id=target_id,
                                worker_name=target_worker.spec.name,
                                tier=stepped_tier,
                                status="failed",
                                success=False,
                                output="",
                                latency_ms=target_worker.spec.timeout_s * 1000.0,
                                error=f"Retry timed out after {target_worker.spec.timeout_s}s.",
                                attempt=2,
                                wave=len(waves),
                            )
                        except Exception as exc:
                            retry_res = WorkerExecutionResult(
                                subtask_id=target_id,
                                worker_name=target_worker.spec.name,
                                tier=stepped_tier,
                                status="failed",
                                success=False,
                                output="",
                                error=f"Retry failed: {str(exc)[:160]}",
                                attempt=2,
                                wave=len(waves),
                            )

                        retry_res = retry_res.model_copy(update={"attempt": 2})
                        if retry_res.model_id:
                            call_simulated_flags.append(retry_res.simulated)
                        ordered_results.append(retry_res)
                        if persist:
                            self_optimizer.record_worker_run(run_id, retry_res)

                        helped = bool(
                            retry_res.success
                            and retry_res.output.strip()
                            and (
                                prior_res is None
                                or not prior_res.success
                                or retry_res.output.strip() != prior_res.output.strip()
                            )
                        )
                        critic_outcome = critic_outcome.model_copy(
                            update={
                                "revised_subtask_ran": True,
                                "revision_helped": helped,
                                "retry_worker_name": retry_res.worker_name,
                                "retry_tier": stepped_tier,
                                "retry_cost_usd": retry_res.cost_usd,
                                "retry_latency_ms": retry_res.latency_ms,
                            }
                        )
                        if helped:
                            results_by_id[target_id] = retry_res
                            if retry_res.worker_name in ("writer_reasoner", "specialist"):
                                final_answer = retry_res.output.strip()
                                answer_tier = stepped_tier

                        retry_node_id = f"worker_{target_id}_retry"
                        nodes.append(
                            DAGNode(
                                id=retry_node_id,
                                label=f"{retry_res.worker_name} retry ({target_id})",
                                node_type="worker",
                                model_id=retry_res.model_id,
                                tier=retry_res.tier,
                                stage=final_stage,
                                lane=0,
                                status="completed" if retry_res.success else "failed",
                                is_escalation=True,
                                latency_ms=retry_res.latency_ms,
                                prompt_tokens=retry_res.prompt_tokens,
                                completion_tokens=retry_res.completion_tokens,
                                cost_usd=retry_res.cost_usd,
                                output_preview=(retry_res.output or retry_res.error or "")[:160],
                                metadata={
                                    "worker_name": retry_res.worker_name,
                                    "subtask_id": target_id,
                                    "attempt": 2,
                                    "revision_helped": helped,
                                    "simulated": retry_res.simulated,
                                },
                            )
                        )
                        edges.append(
                            DAGEdge(
                                id=f"e-critic-retry-{target_id}",
                                source=critic_node_id,
                                target=retry_node_id,
                                label="retry 1x",
                                is_escalation=True,
                            )
                        )
                        final_stage += 1

            if persist:
                self_optimizer.record_critic_run(run_id, critic_outcome)

        # Step 7: Confidence assessment & aggregate metrics
        confidence = evaluate_confidence(
            query=effective_query,
            answer=final_answer,
            tier=answer_tier if answer_tier in ("small", "medium", "large") else "medium",
            profile=profile,
            rag_chunks=collected_rag_chunks,
            web_sources=collected_web_sources,
            tool_results=collected_tool_results,
            verification=None,
            threshold=request.budget.confidence_threshold,
            can_escalate=False,
            force_low_once=False,
        )
        nodes.append(
            DAGNode(
                id="confidence_check",
                label="Confidence Gate",
                node_type="confidence",
                stage=final_stage,
                lane=0,
                status="completed",
                latency_ms=1.5,
                output_preview=f"Score {confidence.score * 100:.1f}% vs {confidence.threshold * 100:.1f}%",
                metadata=confidence.model_dump(),
            )
        )

        # Compute total cost (ALL calls) and stage critical-path latency
        total_cost = round(sum(n.cost_usd for n in nodes), 6)
        stage_max: Dict[int, float] = {}
        for n in nodes:
            stage_max[n.stage] = max(stage_max.get(n.stage, 0.0), n.latency_ms)
        total_latency = round(sum(stage_max.values()), 1)
        total_prompt_tokens = sum(n.prompt_tokens for n in nodes)
        total_completion_tokens = sum(n.completion_tokens for n in nodes)
        total_tokens = total_prompt_tokens + total_completion_tokens

        baseline_large_cost, baseline_large_latency, baseline_source = self._baseline_estimates(
            total_prompt_tokens, total_completion_tokens
        )
        cost_savings_pct = (
            round(max(0.0, (1.0 - total_cost / baseline_large_cost) * 100.0), 1)
            if baseline_large_cost > 0
            else 0.0
        )
        latency_savings_pct = (
            round(max(0.0, (1.0 - total_latency / baseline_large_latency) * 100.0), 1)
            if baseline_large_latency > 0
            else 0.0
        )
        exec_mode, live_calls, sim_calls, fallback_notice = summarize_execution_mode(
            call_simulated_flags
        )

        stopping_reason = (
            f"Orchestrated {len(ordered_results)} subtasks across {len(waves)} wave(s)"
            + (f" ({len(failed_results)} failed/skipped)" if failed_results else "")
        )

        metrics = ExecutionMetrics(
            total_latency_ms=total_latency,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            baseline_large_cost_usd=baseline_large_cost,
            baseline_large_latency_ms=baseline_large_latency,
            baseline_is_estimated=True,
            baseline_source=baseline_source,
            cost_savings_pct=cost_savings_pct,
            latency_savings_pct=latency_savings_pct,
            escalations_triggered=1 if (critic_outcome and critic_outcome.revised_subtask_ran) else 0,
            stopping_reason=stopping_reason,
            execution_mode=exec_mode,
            live_calls_count=live_calls,
            simulated_calls_count=sim_calls,
            fallback_notice=fallback_notice,
        )

        trace = OrchestrationTrace(
            triggered=True,
            mode=request.mode,
            planner=planner_outcome,
            plan=plan,
            worker_results=ordered_results,
            budget_events=budget_ctrl.events,
            loop_guard_events=loop_guard.events,
            critic=critic_outcome,
            synthesis_model=synth_model,
            synthesis_tier=synth_tier,
            synthesis_cost_usd=round(synth_cost, 6),
            synthesis_latency_ms=round(synth_latency, 2),
            total_orchestration_cost_usd=total_cost,
            total_orchestration_latency_ms=total_latency,
            failed_subtask_count=len(failed_results),
            fell_back_to_adaptive=False,
        )

        response = InferenceResponse(
            run_id=run_id,
            timestamp=timestamp,
            query=request.query,
            effective_query=effective_query,
            mode=request.mode,
            answer=final_answer,
            complexity=profile,
            nodes=nodes,
            edges=edges,
            rag_chunks=collected_rag_chunks,
            web_sources=collected_web_sources,
            tool_results=collected_tool_results,
            confidence=confidence,
            verification=None,
            metrics=metrics,
            orchestration=trace.model_dump(),
        )

        if persist:
            self_optimizer.record_run(response)

        await emit("completed", {"response": response.model_dump()})
        return response

    async def _fallback_with_planner_accounting(
        self,
        request: InferenceRequest,
        fallback_executor: Any,
        planner_outcome: PlannerOutcome,
        on_event: Optional[EventCallback],
        persist: bool,
    ) -> InferenceResponse:
        """Fall back to unchanged adaptive pipeline while counting planner cost, latency, and tokens."""
        from ..executor import summarize_execution_mode

        adaptive_req = request.model_copy(update={"mode": "adaptive"})
        base_resp = await fallback_executor.execute(
            adaptive_req,
            on_event=on_event,
            persist=False,
        )

        planner_node = DAGNode(
            id="orchestration_planner",
            label="Task Planner (Fallback)",
            node_type="planner",
            model_id=planner_outcome.planner_model,
            tier=planner_outcome.planner_tier,
            stage=0,
            lane=1,
            status="failed",
            latency_ms=planner_outcome.latency_ms,
            prompt_tokens=planner_outcome.prompt_tokens,
            completion_tokens=planner_outcome.completion_tokens,
            cost_usd=planner_outcome.cost_usd,
            output_preview=(planner_outcome.error_reason or "Planner failed -> fell back to adaptive")[:160],
            metadata={
                "attempts": planner_outcome.attempts,
                "fell_back": True,
                "error_reason": planner_outcome.error_reason,
                "simulated": planner_outcome.simulated,
            },
        )
        combined_nodes = [planner_node] + list(base_resp.nodes)
        total_cost = round(base_resp.metrics.total_cost_usd + planner_outcome.cost_usd, 6)
        total_latency = round(base_resp.metrics.total_latency_ms + planner_outcome.latency_ms, 1)
        total_prompt = base_resp.metrics.total_prompt_tokens + planner_outcome.prompt_tokens
        total_completion = base_resp.metrics.total_completion_tokens + planner_outcome.completion_tokens
        total_tokens = total_prompt + total_completion

        sim_flags = (
            [False] * base_resp.metrics.live_calls_count
            + [True] * base_resp.metrics.simulated_calls_count
        )
        if planner_outcome.attempts > 0 and (
            planner_outcome.cost_usd > 0
            or planner_outcome.prompt_tokens > 0
            or planner_outcome.latency_ms > 0
        ):
            sim_flags.append(planner_outcome.simulated)
        exec_mode, live_calls, sim_calls, fallback_notice = summarize_execution_mode(sim_flags)

        base_cost = base_resp.metrics.baseline_large_cost_usd
        base_lat = base_resp.metrics.baseline_large_latency_ms
        updated_metrics = base_resp.metrics.model_copy(
            update={
                "total_cost_usd": total_cost,
                "total_latency_ms": total_latency,
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens": total_completion,
                "total_tokens": total_tokens,
                "cost_savings_pct": round(max(0.0, (1.0 - total_cost / base_cost) * 100.0), 1)
                if base_cost > 0
                else 0.0,
                "latency_savings_pct": round(max(0.0, (1.0 - total_latency / base_lat) * 100.0), 1)
                if base_lat > 0
                else 0.0,
                "stopping_reason": (
                    f"Planner failed ({planner_outcome.error_reason or 'invalid plan'}); "
                    f"fell back to adaptive pipeline. {base_resp.metrics.stopping_reason}"
                ),
                "execution_mode": exec_mode,
                "live_calls_count": live_calls,
                "simulated_calls_count": sim_calls,
                "fallback_notice": fallback_notice,
            }
        )

        trace = OrchestrationTrace(
            triggered=True,
            mode=request.mode,
            planner=planner_outcome,
            plan=None,
            worker_results=[],
            total_orchestration_cost_usd=planner_outcome.cost_usd,
            total_orchestration_latency_ms=planner_outcome.latency_ms,
            failed_subtask_count=0,
            fell_back_to_adaptive=True,
        )

        response = base_resp.model_copy(
            update={
                "mode": request.mode,
                "nodes": combined_nodes,
                "metrics": updated_metrics,
                "orchestration": trace.model_dump(),
            }
        )
        if persist:
            self_optimizer.record_run(response)
        return response

    @staticmethod
    def _baseline_estimates(
        total_prompt_tokens: int, total_completion_tokens: int
    ) -> tuple[float, float, str]:
        calibrated = self_optimizer.get_calibrated_large_baseline()
        if calibrated and calibrated.get("avg_large_cost_usd", 0) > 0:
            return (
                round(float(calibrated["avg_large_cost_usd"]), 6),
                round(float(calibrated["avg_large_latency_ms"]), 1),
                "calibrated_compare",
            )
        est_large_prompt = max(480, total_prompt_tokens + 360)
        est_large_completion = max(240, total_completion_tokens + 120)
        cost = round(
            settings.estimate_cost_usd("large", est_large_prompt, est_large_completion)
            + settings.estimate_cost_usd("verifier", est_large_prompt + est_large_completion, 120),
            6,
        )
        return cost, 1680.0, "heuristic_estimate"


orchestration_runner = OrchestrationRunner()
