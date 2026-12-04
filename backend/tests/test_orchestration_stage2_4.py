"""Tests for Stage 2 (Critic) and Stage 4 (eval_harness orchestration setups)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from app.config import settings
from app.executor import executor
from app.groq_client import LLMCallResult, groq_client
from app.optimizer import self_optimizer
from app.orchestration import (
    OrchestrationRunner,
    WorkerExecutionResult,
    build_default_registry,
    detect_worker_disagreement,
)
from app.schemas import BudgetConfig, InferenceRequest
from eval_harness import ALL_EVAL_SETUPS, resolve_eval_setups, run_evaluation


@pytest.fixture
def isolated_db(tmp_path: Path):
    orig_db = self_optimizer.db_path
    orig_frozen = self_optimizer.frozen
    try:
        self_optimizer.frozen = False
        self_optimizer.use_isolated_db(tmp_path / "stage2_4.db")
        yield tmp_path / "stage2_4.db"
    finally:
        self_optimizer.frozen = orig_frozen
        self_optimizer.use_isolated_db(orig_db)


def test_disagreement_detector_catches_numeric_and_polarity_conflicts() -> None:
    # Polarity conflict
    r1 = WorkerExecutionResult(
        subtask_id="s1",
        worker_name="document_retriever",
        tier="tool",
        status="completed",
        success=True,
        output="Concurrent Warfarin and Ibuprofen is contraindicated.",
    )
    r2 = WorkerExecutionResult(
        subtask_id="s2",
        worker_name="writer_reasoner",
        tier="medium",
        status="completed",
        success=True,
        output="Taking them together is generally safe.",
    )
    disagreed, reason = detect_worker_disagreement([r1, r2])
    assert disagreed is True
    assert reason is not None

    # Calculator vs writer numeric disagreement
    c1 = WorkerExecutionResult(
        subtask_id="s1",
        worker_name="calculator",
        tier="tool",
        status="completed",
        success=True,
        output="percentage_calculator(25% of 48000) = $12,000",
    )
    w1 = WorkerExecutionResult(
        subtask_id="s2",
        worker_name="writer_reasoner",
        tier="medium",
        status="completed",
        success=True,
        output="The credit is 10% ($4,800).",
    )
    disagreed_num, _ = detect_worker_disagreement([c1, w1])
    assert disagreed_num is True


@pytest.mark.asyncio
async def test_critic_skipped_when_low_risk_no_failures_and_no_disagreement(
    isolated_db,
) -> None:
    prev_sim = settings.force_simulation
    settings.force_simulation = True
    try:
        resp = await executor.execute(
            InferenceRequest(
                query=(
                    "Compare REST and GraphQL trade-offs for internal microservice APIs "
                    "and summarize key migration considerations."
                ),
                mode="orchestrated_forced",
                budget=BudgetConfig(allow_web_search=False, allow_rag=False, allow_tools=False),
            ),
            persist=True,
        )
        assert resp.orchestration is not None
        assert resp.orchestration["triggered"] is True
        # No risk flag, no failure, no disagreement -> critic MUST NOT run
        assert resp.orchestration["critic"] is None
        telemetry = self_optimizer.get_orchestration_telemetry()
        assert telemetry["critic"]["total_triggered"] == 0
    finally:
        settings.force_simulation = prev_sim


@pytest.mark.asyncio
async def test_critic_runs_on_high_risk_and_logs_verdict(isolated_db) -> None:
    prev_sim = settings.force_simulation
    settings.force_simulation = True
    try:
        resp = await executor.execute(
            InferenceRequest(
                query=(
                    "Evaluate the clinical drug interaction risk between Warfarin and Ibuprofen "
                    "for a 72-year-old patient with CKD Stage 3 and propose mandatory clinical "
                    "escalation safeguards."
                ),
                mode="orchestrated_auto",
                budget=BudgetConfig(allow_web_search=False),
            ),
            persist=True,
        )
        assert resp.orchestration is not None
        critic = resp.orchestration["critic"]
        assert critic is not None
        assert critic["triggered"] is True
        assert "risk_flag" in critic["trigger_reasons"]
        assert critic["verdict"] == "pass"

        telemetry = self_optimizer.get_orchestration_telemetry()
        assert telemetry["critic"]["total_triggered"] == 1
        assert telemetry["critic"]["pass_count"] == 1
    finally:
        settings.force_simulation = prev_sim


@pytest.mark.asyncio
async def test_critic_triggers_single_retry_and_tracks_revision_helped_and_cost(
    monkeypatch, isolated_db
) -> None:
    writer_calls = 0
    critic_calls = 0

    plan_json = json.dumps(
        {
            "goal": "Compute percentage and summarize",
            "subtasks": [
                {
                    "id": "s1",
                    "worker": "calculator",
                    "instruction": "Compute 25% of $48,000",
                    "inputs": {"expression_text": "25% of $48,000"},
                    "depends_on": [],
                },
                {
                    "id": "s2",
                    "worker": "writer_reasoner",
                    "instruction": "Summarize the credit amount",
                    "inputs": {},
                    "depends_on": ["s1"],
                },
            ],
            "synthesis_instruction": "Summarize accurately.",
        }
    )

    async def fake_chat(
        tier: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.2,
        context_hints: Dict[str, Any] | None = None,
        response_format: Dict[str, Any] | None = None,
    ) -> LLMCallResult:
        nonlocal writer_calls, critic_calls
        sys_text = str(messages[0].get("content", ""))
        if "Task Planner" in sys_text:
            return LLMCallResult(
                content=plan_json,
                model_id=settings.models[tier].model_id,
                prompt_tokens=100,
                completion_tokens=70,
                latency_ms=50.0,
                cost_usd=0.0001,
                simulated=False,
            )
        if "Orchestration Critic" in sys_text:
            critic_calls += 1
            return LLMCallResult(
                content=json.dumps(
                    {
                        "verdict": "revise_subtask",
                        "target_subtask_id": "s2",
                        "critique": "Writer reported 10% ($4,800) but calculator gave 25% ($12,000). Retry s2.",
                    }
                ),
                model_id=settings.models[tier].model_id,
                prompt_tokens=160,
                completion_tokens=50,
                latency_ms=90.0,
                cost_usd=0.0002,
                simulated=False,
            )
        writer_calls += 1
        if writer_calls == 1:
            # First writer call intentionally disagrees with calculator ($4,800 vs $12,000)
            return LLMCallResult(
                content="The service credit is 10% ($4,800).",
                model_id=settings.models[tier].model_id,
                prompt_tokens=120,
                completion_tokens=20,
                latency_ms=80.0,
                cost_usd=0.00015,
                simulated=False,
            )
        # Retried writer call on stepped-up tier fixes the contradiction
        assert tier == "large"
        return LLMCallResult(
            content="Verified from calculator: 25% of $48,000 is $12,000.",
            model_id=settings.models[tier].model_id,
            prompt_tokens=150,
            completion_tokens=25,
            latency_ms=140.0,
            cost_usd=0.0004,
            simulated=False,
        )

    monkeypatch.setattr(groq_client, "chat_completion", fake_chat)

    runner = OrchestrationRunner(registry=build_default_registry())
    resp = await runner.execute(
        request=InferenceRequest(
            query="What is 25% of $48,000?",
            mode="orchestrated_forced",
            budget=BudgetConfig(max_cost_usd=0.05, allow_web_search=False),
        ),
        fallback_executor=executor,
        persist=True,
    )

    assert critic_calls == 1
    assert writer_calls == 2  # initial + max 1 single-subtask retry
    assert "$12,000" in resp.answer

    critic = resp.orchestration["critic"]
    assert critic["triggered"] is True
    assert "output_disagreement" in critic["trigger_reasons"]
    assert critic["verdict"] == "revise_subtask"
    assert critic["revised_subtask_ran"] is True
    assert critic["revision_helped"] is True
    assert critic["retry_tier"] == "large"
    # Planner (0.0001) + writer1 (0.00015) + critic (0.0002) + writer_retry (0.0004) = 0.00085
    assert resp.metrics.total_cost_usd == pytest.approx(0.00085, abs=1e-6)

    telemetry = self_optimizer.get_orchestration_telemetry()
    assert telemetry["critic"]["total_triggered"] == 1
    assert telemetry["critic"]["revisions_ran"] == 1
    assert telemetry["critic"]["revisions_helped"] == 1
    assert telemetry["critic"]["revision_helped_rate"] == 1.0


@pytest.mark.asyncio
async def test_eval_harness_stage4_orchestrated_setups_isolated_and_frozen(
    tmp_path: Path, isolated_db
) -> None:
    names = [name for name, _ in ALL_EVAL_SETUPS]
    assert "orchestrated_auto" in names
    assert "orchestrated_forced" in names
    assert [n for n, _ in resolve_eval_setups(["adaptive", "orchestrated_auto", "orchestrated_forced"])] == [
        "adaptive",
        "orchestrated_auto",
        "orchestrated_forced",
    ]
    with pytest.raises(ValueError, match="Unknown setup"):
        resolve_eval_setups(["does_not_exist"])

    # Synthetic in-test dataset (never touches external files)
    ds_path = tmp_path / "synthetic_dev.json"
    ds_path.write_text(
        json.dumps(
            {
                "split": "dev",
                "questions": [
                    {
                        "id": "q1",
                        "category": "simple",
                        "question": "What is the capital of Japan?",
                        "gold": "Tokyo",
                        "grading": "contains",
                    },
                    {
                        "id": "q2",
                        "category": "rag_math",
                        "question": "According to our Enterprise Cloud SLA policy, what service credit applies when Tier-1 monthly uptime drops to 98.2% on a $48,000 invoice?",
                        "gold": "12000",
                        "grading": "numeric",
                        "tolerance": 1.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    prev_sim = settings.force_simulation
    settings.force_simulation = True
    try:
        before_runs = self_optimizer.get_telemetry_summary()["total_adaptive_runs"]
        before_orch = self_optimizer.get_orchestration_telemetry()["planner"]["total_runs"]

        report = await run_evaluation(
            dataset_path=ds_path,
            docs_dir=None,
            clear_sample_docs=False,
            repeats=1,
            enable_web=False,
            pace_seconds=0.0,
            checkpoint_path=tmp_path / "ckpt.json",
            export_spotcheck=None,
            spotcheck_count=0,
            calibrate_baseline=False,
            selected_setups=["adaptive", "orchestrated_auto", "orchestrated_forced"],
        )

        # Verify all 3 setups ran with cost accounting and orchestration behavior
        assert report["setups"] == ["adaptive", "orchestrated_auto", "orchestrated_forced"]
        assert report["stats"]["orchestrated_auto"]["runs"] == 2
        assert report["stats"]["orchestrated_auto"]["orch_triggered"] == 1  # simple bypassed, complex triggered
        assert report["stats"]["orchestrated_forced"]["runs"] == 2
        assert report["stats"]["orchestrated_forced"]["orch_triggered"] == 2
        assert report["stats"]["orchestrated_forced"]["total_cost_usd"] > 0

        # Main DB must remain completely untouched (frozen + isolated)
        assert self_optimizer.get_telemetry_summary()["total_adaptive_runs"] == before_runs
        assert self_optimizer.get_orchestration_telemetry()["planner"]["total_runs"] == before_orch
    finally:
        settings.force_simulation = prev_sim
