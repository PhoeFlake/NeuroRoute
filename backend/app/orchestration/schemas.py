"""Schemas for NeuroRoute Stage 1 minimal orchestration layer."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from ..schemas import RiskLevel

TierName = Literal["small", "medium", "large"]
WorkerStatus = Literal[
    "completed",
    "failed",
    "disabled",
    "rejected",
    "skipped_budget",
    "skipped_loop",
    "skipped_dependency",
]


class WorkerSpec(BaseModel):
    """Plugin metadata contract declared by every orchestration worker."""

    name: str = Field(..., min_length=2, max_length=64)
    description: str = Field(..., min_length=10, max_length=600)
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    allowed_tools: List[str] = Field(default_factory=list)
    min_tier: TierName = "small"
    risk_level: RiskLevel = "low"
    timeout_s: float = Field(default=15.0, gt=0.0, le=120.0)
    max_cost_usd: float = Field(default=0.005, ge=0.0, le=0.5)
    enabled: bool = True

    def planner_summary(self) -> Dict[str, Any]:
        """Minimal description exposed to the planner (never full internals or hidden prompts)."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "allowed_tools": list(self.allowed_tools),
            "min_tier": self.min_tier,
            "risk_level": self.risk_level,
        }


class SubtaskSpec(BaseModel):
    """Single node inside a validated planner DAG."""

    id: str = Field(..., min_length=1, max_length=40)
    worker: str = Field(..., min_length=2, max_length=64)
    instruction: str = Field(..., min_length=3, max_length=1200)
    inputs: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    tier_override: Optional[TierName] = None


class ExecutionPlan(BaseModel):
    """Validated 2-to-5 subtask DAG emitted by the planner."""

    goal: str = Field(..., min_length=3, max_length=500)
    subtasks: List[SubtaskSpec] = Field(..., min_length=2, max_length=5)
    synthesis_instruction: str = Field(
        default="Combine the verified worker outputs into a concise, accurate final answer.",
        max_length=600,
    )


class WorkerExecutionResult(BaseModel):
    """Explicit outcome of executing (or skipping/rejecting) a single subtask."""

    subtask_id: str
    worker_name: str
    tier: str
    model_id: Optional[str] = None
    status: WorkerStatus
    success: bool
    output: str = ""
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    simulated: bool = False
    error: Optional[str] = None
    tools_used: List[str] = Field(default_factory=list)
    attempt: int = 1
    wave: int = 0


class PlannerOutcome(BaseModel):
    """Telemetry and output of the planner stage (including repair retries and fallbacks)."""

    plan: Optional[ExecutionPlan] = None
    planner_model: str
    planner_tier: TierName
    json_mode_used: bool = False
    attempts: int = 1
    first_try_valid: bool = False
    repaired: bool = False
    fell_back: bool = False
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    simulated: bool = False
    error_reason: Optional[str] = None
    workers_offered: List[str] = Field(default_factory=list)


class BudgetEvent(BaseModel):
    """Recorded whenever the budget controller blocks or caps an action."""

    subtask_id: str
    worker_name: str
    reason: str
    spent_cost_usd: float
    max_cost_usd: float
    elapsed_latency_ms: float
    max_latency_ms: float


class LoopGuardEvent(BaseModel):
    """Recorded whenever the loop guard blocks a duplicate (worker, normalized_inputs) call."""

    subtask_id: str
    worker_name: str
    signature: str
    reason: str


CriticVerdict = Literal["pass", "revise_subtask", "flag_unresolvable"]


class CriticOutcome(BaseModel):
    """Outcome of the conditional Stage 2 Critic check (and optional max-1 subtask retry)."""

    triggered: bool = False
    trigger_reasons: List[str] = Field(default_factory=list)
    verdict: CriticVerdict = "pass"
    target_subtask_id: Optional[str] = None
    critique: str = ""
    critic_model: Optional[str] = None
    critic_tier: str = "medium"
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    simulated: bool = False
    revised_subtask_ran: bool = False
    revision_helped: Optional[bool] = None
    retry_worker_name: Optional[str] = None
    retry_tier: Optional[str] = None
    retry_cost_usd: float = 0.0
    retry_latency_ms: float = 0.0


class OrchestrationTrace(BaseModel):
    """Full structured delegation trace for an orchestrated (or bypassed) request."""

    triggered: bool
    mode: str
    bypass_reason: Optional[str] = None
    planner: Optional[PlannerOutcome] = None
    plan: Optional[ExecutionPlan] = None
    worker_results: List[WorkerExecutionResult] = Field(default_factory=list)
    budget_events: List[BudgetEvent] = Field(default_factory=list)
    loop_guard_events: List[LoopGuardEvent] = Field(default_factory=list)
    critic: Optional[CriticOutcome] = None
    synthesis_model: Optional[str] = None
    synthesis_tier: Optional[str] = None
    synthesis_cost_usd: float = 0.0
    synthesis_latency_ms: float = 0.0
    total_orchestration_cost_usd: float = 0.0
    total_orchestration_latency_ms: float = 0.0
    failed_subtask_count: int = 0
    fell_back_to_adaptive: bool = False
